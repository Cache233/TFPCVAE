import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, embed_dim_t, embed_dim_f, hidden_dim):  # 移除hp参数
        super(CrossAttention, self).__init__()
        self.query = nn.Linear(embed_dim_f, hidden_dim)  # 直接使用hidden_dim
        self.key = nn.Linear(embed_dim_t, hidden_dim)
        self.value = nn.Linear(embed_dim_t, hidden_dim)
        self.scale = hidden_dim ** -0.5  # 从参数计算scale

    def forward(self, x, y):
        Q = self.query(x)
        K = self.key(y)
        V = self.value(y)
        attention_weights = F.softmax(torch.matmul(Q, K.transpose(-2, -1)) * self.scale, dim=-1)
        return torch.matmul(attention_weights, V)