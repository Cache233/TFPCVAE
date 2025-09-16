import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import datetime
import numpy as np
from decor import DeCoR
from positional_encoding import get_sinusoid_encoding_table
from TimestampEmbedding import TimeFeatureEmbedding, PositionalEmbedding

class TimestampEmbedding(nn.Module):
    def __init__(self, d_model, use_sin_cos=True):
        super(TimestampEmbedding, self).__init__()
        self.d_model = d_model
        self.use_sin_cos = use_sin_cos
        
        self.temporal_embedding = TimeFeatureEmbedding(d_model=d_model, d_inp=3)
        
        if use_sin_cos:
            self.position_embedding = PositionalEmbedding(d_model=d_model)
        
        self.dropout = nn.Dropout(p=0.1)

    def forward(self, time_features=None, timestamps=None):
        device = time_features.device if time_features is not None else timestamps.device
        if time_features is not None:
            if time_features.dim() == 3:
                time_features = time_features.mean(dim=2)
            
            encoded_features = self.temporal_embedding(time_features)
        else:
            raise ValueError("必须提供time_features参数")
        
        if self.use_sin_cos:
            dummy_seq = torch.zeros((encoded_features.size(0), 1), device=device)
            pos_encoding = self.position_embedding(dummy_seq)
            encoded_features = encoded_features + pos_encoding.squeeze(1)
        
        encoded_features = self.dropout(encoded_features)
            
        return encoded_features

class LocalTemporalBranch(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64, kernel_size=3, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, hidden_dim, kernel_size, padding=kernel_size//2)
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(2)
        
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size, padding=kernel_size//2)
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_in', nonlinearity='leaky_relu')
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(2)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        
        self.timestamp_embedding = TimestampEmbedding(d_model=in_channels, use_sin_cos=True)

    def forward(self, x, timestamps=None, time_features=None):
        B, C, T = x.shape
        
        if time_features is not None:
            ts_embedding = self.timestamp_embedding(time_features=time_features)
            
            ts_embedding = ts_embedding.unsqueeze(-1).expand(-1, -1, x.size(2))
            
            x = x + ts_embedding
        
        elif timestamps is not None:
            ts_embedding = self.timestamp_embedding(timestamps=timestamps)
            
            if len(ts_embedding.shape) == 2:
                ts_embedding = ts_embedding.unsqueeze(-1).expand(-1, -1, x.size(2))
            else:
                ts_embedding = ts_embedding.permute(0, 2, 1)
                
            x = x + ts_embedding
        
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.global_pool(x)
        x = self.dropout(x).squeeze(-1)
        return x

class GlobalTemporalFusion(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, bidirectional=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=False,
            bidirectional=bidirectional,
            dropout=0.0
        )
        
        if bidirectional:
            self.projection = nn.Linear(2 * hidden_dim, hidden_dim)
        else:
            self.projection = nn.Identity()

    def forward(self, x):
        x_orig = x
        
        x = x.unsqueeze(1).permute(1, 0, 2)
        
        out, _ = self.lstm(x)
        
        out = out.squeeze(0)
        
        out = self.projection(out)
        
        return out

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
        local_features = self.local_branch(x, timestamps, time_features)
        
        global_features = self.global_fusion(local_features)
        
        return global_features.unsqueeze(1)