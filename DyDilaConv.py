import torch
from torch import nn
import torch.nn.functional as F
import math

class DynamicDilationConv(nn.Module):
    """
    动态膨胀卷积 (Dynamic Dilation Convolution)
    通过学习膨胀率来动态调整卷积的感受野和采样位置
    """
    def __init__(self, dim, kernel_size, groups=1, base_dilation=1, stride=1, max_dilation=10):
        super(DynamicDilationConv, self).__init__()
        self.c_in = dim
        self.kernel_size = kernel_size
        self.base_dilation = base_dilation
        self.max_dilation = max_dilation
        self.stride = stride
        self.groups = groups
        
        # 可学习的卷积权重
        self.weight = nn.Parameter(torch.randn(dim, dim//groups, kernel_size))
        
        # 膨胀率预测网络 - 预测每个位置的膨胀系数
        self.dilation_predictor = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=groups, bias=False),
            nn.ReLU(),
            nn.Conv1d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()  # 输出范围[0,1]
        )
        
    def get_dilated_indices(self, seq_length, dilation_factors):
        """
        根据预测的膨胀因子生成采样索引
        
        Args:
            seq_length: 序列长度
            dilation_factors: 形状为 [B, 1, L] 的张量，包含每个位置的膨胀因子
            
        Returns:
            采样索引张量
        """
        batch_size = dilation_factors.shape[0]
        
        # 将膨胀因子缩放到[1, max_dilation]范围
        scaled_factors = 1.0 + (self.max_dilation - 1.0) * dilation_factors  # [B, 1, L]
        
        # 生成基础卷积核位置
        half_width = (self.kernel_size - 1) // 2
        base_indices = torch.arange(-half_width, half_width + 1, device=dilation_factors.device)
        base_indices = base_indices.view(1, 1, 1, self.kernel_size)  # [1, 1, 1, K]
        
        # 为每个位置生成中心索引
        center_indices = torch.arange(0, seq_length, device=dilation_factors.device)
        center_indices = center_indices.view(1, 1, -1, 1)  # [1, 1, L, 1]
        
        # 应用动态膨胀因子
        scaled_factors = scaled_factors.view(batch_size, 1, -1, 1)  # [B, 1, L, 1]
        dilated_offsets = base_indices * scaled_factors  # [B, 1, L, K]
        
        # 计算最终采样位置
        indices = center_indices + dilated_offsets  # [B, 1, L, K]
        
        # 裁剪到有效范围
        indices = torch.clamp(indices, 0, seq_length - 1)
        
        return indices.long()
    
    def forward(self, x):
        """
        Args:
            x: 输入张量 [B, C, L]
            
        Returns:
            输出张量 [B, C, L]
        """
        batch_size, channels, seq_length = x.shape
        
        # 预测膨胀因子
        dilation_factors = self.dilation_predictor(x)  # [B, 1, L]
        
        # 获取动态采样索引
        indices = self.get_dilated_indices(seq_length, dilation_factors)  # [B, 1, L, K]
        
        # 如果分组数小于通道数，复制索引以匹配通道数
        if self.groups < channels:
            indices = indices.repeat(1, channels // self.groups, 1, 1)  # [B, C, L, K]
        
        # 准备输入数据用于采样
        x_unfold = x.unsqueeze(-1).repeat(1, 1, 1, self.kernel_size)  # [B, C, L, K]
        
        # 使用索引进行采样
        sampled_x = torch.zeros_like(x_unfold)
        for b in range(batch_size):
            for c in range(channels):
                for k in range(self.kernel_size):
                    idx = indices[b, c % (channels // self.groups), :, k]
                    sampled_x[b, c, :, k] = x[b, c, idx]
        
        # 应用卷积权重
        # 首先将采样后的数据重塑为卷积可处理的形式
        sampled_x = sampled_x.permute(0, 1, 3, 2)  # [B, C, K, L]
        sampled_x = sampled_x.reshape(batch_size, channels, -1)  # [B, C, K*L]
        
        # 应用权重
        output = F.conv1d(
            sampled_x, 
            self.weight, 
            stride=self.kernel_size, 
            groups=self.groups
        )
        
        # 重塑回原始形状
        output = output.view(batch_size, channels, seq_length)
        
        return output

class DyDilaBlock(nn.Module):
    """
    动态膨胀卷积块，包含残差连接和归一化层
    """
    def __init__(self, dim, kernel_size=3, groups=1, base_dilation=1, max_dilation=10):
        super(DyDilaBlock, self).__init__()
        
        self.dy_dila_conv = DynamicDilationConv(
            dim=dim,
            kernel_size=kernel_size,
            groups=groups,
            base_dilation=base_dilation,
            max_dilation=max_dilation
        )
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: 输入张量 [B, L, C]
            
        Returns:
            输出张量 [B, L, C]
        """
        # 转换为卷积格式
        x_conv = x.transpose(1, 2)  # [B, C, L]
        
        # 应用动态膨胀卷积
        conv_out = self.dy_dila_conv(x_conv)  # [B, C, L]
        conv_out = conv_out.transpose(1, 2)  # [B, L, C]
        
        # 残差连接和归一化
        x = x + conv_out
        x = self.norm1(x)
        
        # FFN
        ffn_out = self.ffn(x)
        x = x + ffn_out
        x = self.norm2(x)
        
        return x

# 更高效的实现版本 - 使用grid_sample进行插值
class EfficientDynamicDilationConv(nn.Module):
    """
    高效的动态膨胀卷积 - 使用grid_sample实现
    """
    def __init__(self, dim, kernel_size, groups=1, base_dilation=1, stride=1, max_dilation=10):
        super(EfficientDynamicDilationConv, self).__init__()
        self.c_in = dim
        self.kernel_size = kernel_size
        self.base_dilation = base_dilation
        self.max_dilation = max_dilation
        self.stride = stride
        self.groups = groups
        
        # 可学习的卷积权重
        self.weight = nn.Parameter(torch.randn(dim, dim//groups, kernel_size))
        
        # 膨胀率预测网络
        self.dilation_predictor = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=groups, bias=False),
            nn.ReLU(),
            nn.Conv1d(dim, 1, kernel_size=1, bias=False),
            nn.Sigmoid()  # 输出范围[0,1]
        )
    
    def forward(self, x):
        """
        Args:
            x: 输入张量 [B, C, L]
            
        Returns:
            输出张量 [B, C, L]
        """
        batch_size, channels, seq_length = x.shape
        
        # 预测膨胀因子
        dilation_factors = self.dilation_predictor(x)  # [B, 1, L]
        
        # 将膨胀因子缩放到[1, max_dilation]范围
        scaled_factors = 1.0 + (self.max_dilation - 1.0) * dilation_factors  # [B, 1, L]
        
        # 生成采样网格
        half_width = (self.kernel_size - 1) / 2
        base_offsets = torch.linspace(-half_width, half_width, self.kernel_size, device=x.device)
        base_offsets = base_offsets.view(1, 1, 1, -1)  # [1, 1, 1, K]
        
        # 生成位置索引
        positions = torch.linspace(0, seq_length - 1, seq_length, device=x.device)
        positions = positions.view(1, 1, -1, 1)  # [1, 1, L, 1]
        
        # 应用动态膨胀
        scaled_factors = scaled_factors.view(batch_size, 1, -1, 1)  # [B, 1, L, 1]
        sampling_offsets = base_offsets * scaled_factors  # [B, 1, L, K]
        
        # 计算采样位置
        sampling_positions = positions + sampling_offsets  # [B, 1, L, K]
        
        # 归一化到[-1, 1]范围用于grid_sample
        normalized_positions = 2.0 * sampling_positions / (seq_length - 1) - 1.0
        
        # 准备grid_sample的网格
        grid = torch.zeros(batch_size, seq_length, self.kernel_size, 2, device=x.device)
        grid[..., 0] = normalized_positions.squeeze(1)  # x坐标
        grid[..., 1] = 0  # y坐标固定为0（1D情况）
        
        # 对每个通道组应用grid_sample
        output_chunks = []
        chunk_size = channels // self.groups
        
        for g in range(self.groups):
            start_idx = g * chunk_size
            end_idx = (g + 1) * chunk_size
            
            # 提取当前组的特征
            x_group = x[:, start_idx:end_idx, :].unsqueeze(3)  # [B, C_g, L, 1]
            
            # 应用grid_sample - 转换为4D格式
            x_group = x_group.permute(0, 2, 3, 1)  # [B, L, 1, C_g]
            sampled = F.grid_sample(
                x_group.permute(0, 3, 1, 2),  # [B, C_g, L, 1]
                grid,                          # [B, L, K, 2]
                mode='bilinear',
                padding_mode='border',
                align_corners=True
            )  # [B, C_g, L, K]
            
            # 应用卷积权重
            weight_g = self.weight[start_idx:end_idx]  # [C_g, C_g/groups, K]
            sampled = sampled.permute(0, 1, 3, 2)  # [B, C_g, K, L]
            
            # 重塑为标准卷积格式
            sampled = sampled.reshape(batch_size, chunk_size, -1)  # [B, C_g, K*L]
            
            # 应用1D卷积
            out_g = F.conv1d(
                sampled,
                weight_g,
                stride=self.kernel_size,
                groups=1
            )  # [B, C_g, L]
            
            output_chunks.append(out_g)
        
        # 合并所有组的输出
        output = torch.cat(output_chunks, dim=1)  # [B, C, L]
        
        return output
