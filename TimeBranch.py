import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import datetime
import numpy as np
from decor import DeCoR
from positional_encoding import get_sinusoid_encoding_table
from TimestampEmbedding import TimeFeatureEmbedding, PositionalEmbedding

# '''
# SOTA版（简单CNN+LSTM）
# '''
# -------------------------------
# TimestampEmbedding：时间戳编码
# -------------------------------
class TimestampEmbedding(nn.Module):
    def __init__(self, d_model, use_sin_cos=True):
        super(TimestampEmbedding, self).__init__()
        self.d_model = d_model
        self.use_sin_cos = use_sin_cos
        
        # 使用TimeFeatureEmbedding进行时间特征编码
        self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, d_inp=3)  # 输入维度为3：分钟、小时和天
        
        # 可选的位置编码
        if use_sin_cos:
            self.position_embedding = PositionalEmbedding(d_model=d_model)
        
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, time_features=None, timestamps=None):
        """
        :param time_features: shape [batch, 3, seq_len] 预处理的时间特征（分钟、小时和天）
        :param timestamps: shape [batch, seq_len] or [batch], unix 时间戳 (int64)，兼容旧接口
        """
        device = time_features.device if time_features is not None else timestamps.device
        # 如果提供了预处理的时间特征，直接使用
        if time_features is not None:
            # 调整维度 [batch, 3, seq_len] -> [batch, 3]
            if time_features.dim() == 3:
                # 取每个时间序列的平均值作为特征
                time_features = time_features.mean(dim=2)  # [batch, 3]
            
            # 编码时间特征
            encoded_features = self.temporal_embedding(time_features)
        else:
            # 如果没有提供时间特征，使用默认编码
            # 这里可以添加从timestamps生成时间特征的逻辑
            raise ValueError("必须提供time_features参数")
        
        # 添加位置编码（如果启用）
        if self.use_sin_cos:
            # 创建一个虚拟的序列维度，因为PositionalEmbedding需要序列输入
            dummy_seq = torch.zeros((encoded_features.size(0), 1), device=device)
            pos_encoding = self.position_embedding(dummy_seq)
            encoded_features = encoded_features + pos_encoding.squeeze(1)
        
        # 应用dropout
        encoded_features = self.dropout(encoded_features)
        
        # 恢复原始形状
        # if len(orig_shape) > 1:
        #     encoded_features = encoded_features.view(*orig_shape, self.d_model)
            
        return encoded_features

# -------------------------------
# 1. LocalTemporalBranch：每个窗口提取单个特征向量
# -------------------------------
class LocalTemporalBranch(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64, kernel_size=3, dropout=0.1):
        super().__init__()
        #--------------------两层卷积------------------------
        self.conv1 = nn.Conv1d(in_channels, hidden_dim, kernel_size, padding=kernel_size//2)
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size//2)
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)

        # 全局池化：将每个窗口压缩为一个特征向量
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        
        # 时间戳编码 - 使用新的TimestampEmbedding
        self.timestamp_embedding = TimestampEmbedding(d_model=in_channels, use_sin_cos=True)

    def forward(self, x, timestamps=None, time_features=None):
        """
        x: (B, 1, T) - B 个独立窗口
        timestamps: (B, T) - 对应的时间戳，可选
        time_features: (B, 2, T) - 预处理的时间特征，可选
        return: (B, H) - 每个窗口的全局特征向量
        """
        B, C, T = x.shape
        
        # 使用时间特征编码
        if time_features is not None:
            # 直接使用预处理的时间特征
            ts_embedding = self.timestamp_embedding(time_features=time_features)
            
            # 扩展为 [B, d_model, T]
            ts_embedding = ts_embedding.unsqueeze(-1).expand(-1, -1, x.size(2))
            
            # 将时间戳编码加到输入上
            x = x + ts_embedding
        
        # 兼容旧接口 - 使用原始时间戳
        elif timestamps is not None:
            # 获取时间戳编码
            ts_embedding = self.timestamp_embedding(timestamps=timestamps)  # [B, T, C] 或 [B, C]
            
            # 调整维度以匹配输入
            if len(ts_embedding.shape) == 2:  # [B, C]
                # 扩展为 [B, C, T]
                ts_embedding = ts_embedding.unsqueeze(-1).expand(-1, -1, x.size(2))
            else:  # [B, T, C]
                # 调整为 [B, C, T]
                ts_embedding = ts_embedding.permute(0, 2, 1)
                
            # 将时间戳编码加到输入上
            x = x + ts_embedding
        
        #--------------------两层卷积------------------------
        x = self.pool1(self.relu1(self.conv1(x)))          # (B, H, T/2)
        x = self.pool2(self.relu2(self.conv2(x)))          # (B, H, T/4)
        x = self.global_pool(x)                            # (B, H, 1)
        x = self.dropout(x).squeeze(-1)                    # (B, H)
        return x  # 每个窗口 → 一个特征向量

class GlobalTemporalFusion(nn.Module):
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
        x: (B, H) - 来自 LocalTemporalBranch 的特征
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
        
        return out  # (B, hidden_dim)

# -------------------------------
# 3. TimeBranch：整合 CNN 和 LSTM
# -------------------------------
class TimeBranch(nn.Module):
    def __init__(self, 
                 window_size: int = 128,
                 hidden_dim: int = 64,
                 kernel_size: int = 3,
                 bidirectional: bool = False):
        super().__init__()
        self.local_branch = LocalTemporalBranch(
            in_channels=1,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size
        )
        self.global_fusion = GlobalTemporalFusion(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            bidirectional=bidirectional
        )
        
        self.feature_dim = hidden_dim

    def forward(self, x, timestamps=None, time_features=None):
        """
        x: (B, 1, T) - B 个独立窗口
        timestamps: (B, T) - 对应的时间戳，可选
        time_features: (B, 2, T) - 预处理的时间特征，可选
        return: (B, 1, feature_dim) - 每个窗口的最终特征向量
        """
        # 1. 提取每个窗口的局部特征 → (B, H)
        local_features = self.local_branch(x, timestamps, time_features)
        
        # 2. LSTM 对整个 batch 建模 → (B, feature_dim)
        global_features = self.global_fusion(local_features)
        
        # 3. 确保输出形状为 (B, 1, feature_dim)
        # return local_features.unsqueeze(1)  # (B, 1, feature_dim)
        return global_features.unsqueeze(1)  # (B, 1, feature_dim)