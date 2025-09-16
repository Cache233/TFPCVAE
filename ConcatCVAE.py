import torch
import numpy as np
import math
from torch import nn
from torch.nn import functional as F
import pywt
from TimeBranch import TimeBranch
from FreqBranch import FreqBranch


class ConcatCVAE(nn.Module):
    def __init__(
        self,
        hp,
        gamma: float = 1000.0,
        max_capacity: int = 25,
        Capacity_max_iter: int = 1e5,
        loss_type: str = "C",
    ):
        super(ConcatCVAE, self).__init__()
        self.hp = hp
        self.num_iter = 0
        self.step_max = 0
        self.gamma = gamma
        self.loss_type = loss_type
        self.C_max = torch.Tensor([max_capacity])
        self.C_stop_iter = Capacity_max_iter
        
        # 特征提取分支
        self.timebranch = TimeBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        self.freqbranch = FreqBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        
        # 单一Encoder，输入为拼接后的时频域特征
        # 输入维度: 2*hp.condition_emb_dim + hp.window
        concat_input_dim = 2 * hp.condition_emb_dim + hp.window
        self.encoder = nn.Sequential(
            nn.Linear(concat_input_dim, 200),
            nn.Tanh(),
            nn.Linear(200, 100),
            nn.Tanh(),
        )
        self.fc_mu = nn.Linear(100, hp.latent_dim)
        self.fc_var = nn.Sequential(
            nn.Linear(100, hp.latent_dim),
            nn.Softplus(),
        )
        
        # Decoder，输入为隐变量和时频域特征
        decoder_in_dim = hp.latent_dim + 2 * hp.condition_emb_dim  # z + h_time + h_freq
        self.decoder_input = nn.Linear(decoder_in_dim, 100)
        self.decoder = nn.Sequential(
            nn.Linear(100, 100),
            nn.Tanh(),
            nn.Linear(100, hp.window),
            nn.Tanh(),
        )
        self.fc_mu_x = nn.Linear(hp.window, hp.window)
        self.fc_var_x = nn.Sequential(
            nn.Linear(hp.window, hp.window), 
            nn.Softplus()
        )
        self.dropout = nn.Dropout(hp.dropout_rate)

    def extract_features(self, x, t=None, time_features=None):
        """提取时域和频域特征"""
        feat_time = self.timebranch(x, t, time_features)  # (B, 1, emb_dim)
        feat_time = feat_time.squeeze(1)
        
        feat_freq = self.freqbranch(x)  # (B, 1, emb_dim)
        feat_freq = feat_freq.squeeze(1)
        
        return feat_time, feat_freq

    def encode(self, x, feat_time, feat_freq):
        """编码器：将时域特征、频域特征和原始数据拼接后送入编码器"""
        # 拼接特征
        concat_features = torch.cat([feat_time, feat_freq, x.squeeze(1)], dim=1)
        # 编码
        h = self.encoder(concat_features)
        mu = self.fc_mu(h)
        var = self.fc_var(h)
        return mu, var

    def reparameterize(self, mu, var):
        """重参数化技巧"""
        std = torch.sqrt(1e-7 + var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def decode(self, z, feat_time, feat_freq):
        """解码器：将隐变量和时频域特征拼接后送入解码器"""
        # 拼接隐变量和特征
        z_cat = torch.cat([z, feat_time, feat_freq], dim=1)
        h = self.decoder_input(z_cat)
        h = self.decoder(h)
        mu_x = self.fc_mu_x(h)
        var_x = self.fc_var_x(h)
        return mu_x, var_x

    def forward(self, x, mode, y, t=None, time_features=None):
        """模型的前向传播
        
        根据不同的模式(训练/测试)执行不同的前向传播流程
        
        Args:
            x: 输入时间序列数据
            mode: 运行模式 ('train'/'valid'/'test')
            y: 数据掩码，标记缺失或异常数据
            t: 时间戳数据，可选
            time_features: 预处理的时间特征，可选
            
        Returns:
            训练模式: [mu_x, var_x, rec_x, mu, var, loss] - 重构参数和损失
            测试模式: MCMC优化后的结果
        """
        if mode == "train" or mode == "valid":
            # 提取时频域特征
            feat_time, feat_freq = self.extract_features(x, t, time_features)
            
            # 编码
            mu, var = self.encode(x, feat_time, feat_freq)
            
            # 重参数化
            z = self.reparameterize(mu, var)
            
            # 解码
            mu_x, var_x = self.decode(z, feat_time, feat_freq)
            rec_x = self.reparameterize(mu_x, var_x)
            
            # 损失
            loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu, var, y, z)
            
            # 返回结果
            return [mu_x, var_x, rec_x, mu, var, loss]
        else:
            # 测试模式：使用MCMC优化异常检测
            y = y.unsqueeze(1)
            return self.MCMC(x, t, time_features)

    def MCMC(self, x, t=None, time_features=None):
        """MCMC优化异常检测"""
        origin_x = x.clone()
        for i in range(10):
            # 提取特征
            feat_time, feat_freq = self.extract_features(x, t, time_features)
            
            # 编码
            mu, var = self.encode(x, feat_time, feat_freq)
            
            # 重参数化
            z = self.reparameterize(mu, var)
            
            # 解码
            mu_x, var_x = self.decode(z, feat_time, feat_freq)
            
            # 计算重构概率
            recon = -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
            
            # 根据不同的MCMC模式更新x
            temp = (
                torch.from_numpy(np.percentile(recon.cpu(), self.hp.mcmc_rate, axis=-1))
                .unsqueeze(1)
                .repeat(1, self.hp.window)
            ).to(x.device)
            
            if self.hp.mcmc_mode == 0:
                l = (temp < recon).int()
                x = mu_x * (1 - l) + origin_x.squeeze(1) * l
            if self.hp.mcmc_mode == 1:
                l = (self.hp.mcmc_value < recon).int()
                x = origin_x.squeeze(1) * l + mu_x * (1 - l)
            if self.hp.mcmc_mode == 2:
                l = torch.ones_like(origin_x.squeeze(1))
                l[:, -1] = 0
                x = origin_x.squeeze(1) * l + (1 - l) * mu_x
                
            x = x.unsqueeze(1)
            
        # 计算最终重构概率
        prob_all = 0
        feat_time, feat_freq = self.extract_features(x, t, time_features)
        mu, var = self.encode(x, feat_time, feat_freq)
        
        for i in range(128):
            z = self.reparameterize(mu, var)
            mu_x, var_x = self.decode(z, feat_time, feat_freq)
            prob_all += -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
            
        recon_prob = (prob_all / 128).unsqueeze(1)  # [B, 1, T]
        return x, recon_prob

    def loss_func(self, mu_x, var_x, input, mu, var, y, z, mode="nottrain"):
        """损失函数"""
        if mode == "train":
            self.num_iter += 1
            self.num_iter = self.num_iter % 100
            
        kld_weight = 0.005
        mu_x = mu_x.squeeze(1) if mu_x.dim() > 1 else mu_x
        var_x = var_x.squeeze(1) if var_x.dim() > 1 else var_x
        input = input.squeeze(1) if input.dim() > 1 else input
        
        # 重构损失
        recon_loss = torch.mean(
            0.5 * torch.mean(y * (torch.log(var_x) + (input - mu_x) ** 2 / var_x), dim=1),
            dim=0,
        )
        
        # KL散度损失
        m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(1, self.hp.latent_dim)
        kld_loss = torch.mean(
            0.5 * torch.mean(m * (z**2) - torch.log(var) - (z - mu) ** 2 / var, dim=1),
            dim=0,
        )
        
        # 根据不同的损失类型计算总损失
        if self.loss_type == "B":
            self.C_max = self.C_max.to(input.device)
            C = torch.clamp(
                self.C_max / self.C_stop_iter * self.num_iter, 0, self.C_max.data[0]
            )
            loss = recon_loss + self.gamma * kld_weight * (kld_loss - C).abs()
        elif self.loss_type == "C":
            loss = recon_loss + kld_loss
        elif self.loss_type == "D":
            loss = recon_loss + self.num_iter / 100 * kld_loss
        else:
            raise ValueError("Undefined loss type.")
            
        return loss
