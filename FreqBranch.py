from pytorch_lightning import LightningModule
from torch.utils.data import DataLoader
from dataset import UniDataset
import argparse
from torch import optim
from collections import OrderedDict
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import data_augment
from get_f1_score import best_f1, delay_f1, best_f1_without_pointadjust
from torch.utils.data.distributed import DistributedSampler
from CrossAttention import CrossAttention
import pywt
import warnings

class LocalFrequencyBranch(nn.Module):
# class FreqBranch(nn.Module):
    def __init__(self, window_size, hidden_dim=64):
        super().__init__()
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.window_size, self.hidden_dim),
            nn.Tanh()
        )
    def forward(self, x):
        # x: (B, 1, T)
        # 只保留全局频率特征处理
        f_global = torch.fft.rfft(x[:, :, :-1], dim=-1)  # (B, 1, T//2+1)
        f_global = torch.cat((f_global.real, f_global.imag), dim=-1)  # (B, 1, 2*(T//2+1))
        B, C, F = f_global.shape
        # 频域自注意力
        # 这里直接用f_global作为query/key/value
        # f_global_attn_out, _ = self.freq_self_attn(f_global, f_global, f_global)  # (B, 1, 2*(T//2+1))
        # 使用MLP将最后一维从 2*(T//2+1) 映射到 hidden_dim，激活函数为Tanh
        f_global_attn_out = self.mlp(f_global)
        return f_global_attn_out.squeeze(1)  # (B, 1, hidden_dim)

# # -------------------------------
# # 2. GlobalTemporalFusion：关键修正 - 统一输出维度
# # -------------------------------
class GlobalFrequencyFusion(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, bidirectional=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        
        # LSTM配置
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=False,
            bidirectional=bidirectional,
            dropout=0.0
        )
        
        # ✅ 关键修正：当使用双向LSTM时，添加投影层
        if bidirectional:
            # 将 2*hidden_dim 投影回 hidden_dim
            self.projection = nn.Linear(2 * hidden_dim, hidden_dim)
        else:
            self.projection = nn.Identity()

    def forward(self, x):
        """
        x: (B, H) - 来自 LocalFrequencyBranch 的特征
        return: (B, hidden_dim) - 统一维度的特征
        """
        # 保存原始输入用于残差连接
        x_orig = x
        
        # 转换为 LSTM 输入格式: (seq_len, batch, features)
        x = x.unsqueeze(1).permute(1, 0, 2)  # (1, B, H)
        
        # LSTM 处理
        out, _ = self.lstm(x)  # (1, B, output_dim)
        
        # ✅ 关键修正：统一输出维度
        out = out.squeeze(0)  # (B, output_dim)
        
        # 如果是双向LSTM，投影回原始维度
        out = self.projection(out)  # (B, hidden_dim)
        
        # 残差连接：加上原始输入
        # 注意：如果维度不匹配，需要调整x_orig的维度
        if out.shape == x_orig.shape:
            out = out + x_orig
            
        return out  # (B, hidden_dim)

# # -------------------------------
# # 4. TimeBranch：整合 CNN 和 LSTM
# # -------------------------------
class FreqBranch(nn.Module):
    def __init__(self, 
                 window_size: int = 128,
                 hidden_dim: int = 64,
                 kernel_size: int = 3,
                 bidirectional: bool = False):
        super().__init__()
        self.local_branch = LocalFrequencyBranch(
            window_size=window_size, 
            hidden_dim=hidden_dim
        )
        self.global_fusion = GlobalFrequencyFusion(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            bidirectional=bidirectional
        )
        
        self.feature_dim = hidden_dim

    def forward(self, x):
        """
        x: (B, 1, T) - B 个独立窗口
        return: (B, 1, feature_dim) - 每个窗口的最终特征向量
        """
        # 1. 提取每个窗口的局部特征 → (B, H)
        local_features = self.local_branch(x)
        
        # 2. LSTM 对整个 batch 建模 → (B, feature_dim)
        global_features = self.global_fusion(local_features)
        
        # 3. 确保输出形状为 (B, 1, feature_dim)
        # return local_features.unsqueeze(1)  # (B, 1, feature_dim)
        return global_features.unsqueeze(1)  # (B, 1, feature_dim)
'''
频域自注意力
'''
# class FreqBranch(nn.Module):
#     def __init__(self, window_size, hidden_dim=64, num_heads=3):
#         """
#         初始化 FreqBranch 模块。

#         参数:
#             window_size (int): 输入时间窗口的大小。
#             hidden_dim (int): 隐藏层以及最终输出的维度。
#                               注意：此值必须能被 num_heads 整除。
#             num_heads (int): 注意力头的数量。
#         """
#         super().__init__()

#         # --- 合理性检查 ---
#         # 确保我们选择的 hidden_dim 可以被 num_heads 整除。
#         assert hidden_dim % num_heads == 0, f"隐藏维度 'hidden_dim' ({hidden_dim}) 必须能被注意力头数 'num_heads' ({num_heads}) 整除。"

#         self.window_size = window_size
#         self.hidden_dim = hidden_dim
#         self.num_heads = num_heads

#         # 计算FFT变换并拼接实部/虚部后的原始特征维度。
#         freq_feature_dim = 2 * (self.window_size // 2 + 1)

#         # --- 修改部分：添加线性投影层 ---
#         # 这个层的作用是将原始的频率特征投影到我们期望的 hidden_dim，
#         # 这个 hidden_dim 将作为后续注意力机制的 embed_dim。
#         self.projection = nn.Linear(freq_feature_dim, self.hidden_dim)

#         # --- 修改部分：频域自注意力层 ---
#         # 现在，embed_dim 使用的是 self.hidden_dim，这是一个我们可控且能被整除的维度。
#         self.freq_self_attn = nn.MultiheadAttention(
#             embed_dim=self.hidden_dim,
#             num_heads=self.num_heads,
#             batch_first=True  # 输入输出格式为 (B, Seq, Feature)
#         )

#         # --- 修改部分：MLP 层 ---
#         # MLP 现在的输入维度是注意力层的输出维度，即 hidden_dim。
#         self.mlp = nn.Sequential(
#             nn.Linear(self.hidden_dim, self.hidden_dim),
#             nn.Tanh()
#         )

#     def forward(self, x):
#         # x 的形状应为: (B, 1, T)，其中 T 是 window_size
        
#         # 对整个时间窗口进行快速傅里叶变换
#         f_global = torch.fft.rfft(x, dim=-1)  # (B, 1, window_size//2 + 1)
        
#         # 拼接实部和虚部，构成一个完整的特征向量
#         f_global = torch.cat((f_global.real, f_global.imag), dim=-1)  # (B, 1, 2*(window_size//2+1))
        
#         # --- 新增步骤：应用投影层 ---
#         f_projected = self.projection(f_global) # 输出形状变为 (B, 1, hidden_dim)

#         # 进行频域自注意力计算
#         # 查询(Query), 键(Key), 值(Value) 全部使用投影后的频率特征。
#         f_attn_out, _ = self.freq_self_attn(f_projected, f_projected, f_projected) # 输出形状仍为 (B, 1, hidden_dim)

#         # 通过最后的MLP层
#         # output = self.mlp(f_attn_out) # 输出形状保持 (B, 1, hidden_dim)
#         output = f_attn_out # 输出形状保持 (B, 1, hidden_dim)
        
#         return output