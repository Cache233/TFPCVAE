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
    def __init__(self, window_size, hidden_dim=64):
        super().__init__()
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(self.window_size, self.hidden_dim),
            nn.Tanh()
        )
    def forward(self, x):
        f_global = torch.fft.rfft(x[:, :, :-1], dim=-1)
        f_global = torch.cat((f_global.real, f_global.imag), dim=-1)
        B, C, F = f_global.shape
        f_global_attn_out = self.mlp(f_global)
        return f_global_attn_out.squeeze(1)

class GlobalFrequencyFusion(nn.Module):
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
        
        if out.shape == x_orig.shape:
            out = out + x_orig
            
        return out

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
        local_features = self.local_branch(x)
        
        global_features = self.global_fusion(local_features)
        
        return global_features.unsqueeze(1)