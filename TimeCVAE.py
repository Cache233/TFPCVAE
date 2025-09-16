import torch
import numpy as np
import math
from torch import nn
from torch.nn import functional as F
import pywt
from TimeBranch import TimeBranch

class TimeCVAE(nn.Module):
    def __init__(
        self,
        hp,
        gamma: float = 1000.0,
        max_capacity: int = 25,
        Capacity_max_iter: int = 1e5,
        loss_type: str = "C",
    ):
        super(TimeCVAE, self).__init__()
        self.hp = hp
        self.num_iter = 0
        self.step_max = 0
        self.gamma = gamma
        self.loss_type = loss_type
        self.C_max = torch.Tensor([max_capacity])
        self.C_stop_iter = Capacity_max_iter
        # 时域Encoder
        self.time_encoder = nn.Sequential(
            nn.Linear(hp.condition_emb_dim + hp.window, 100),
            nn.Tanh(),
            nn.Linear(100, 100),
            nn.Tanh(),
        )
        self.time_fc_mu = nn.Linear(100, hp.latent_dim)
        self.time_fc_var = nn.Sequential(
            nn.Linear(100, hp.latent_dim),
            nn.Softplus(),
        )
        # 特征提取分支
        self.timebranch = TimeBranch(hidden_dim=hp.condition_emb_dim)
        # 单一Decoder，输入为拼接后的隐变量
        decoder_in_dim = hp.latent_dim + hp.window
        self.decoder_input = nn.Linear(decoder_in_dim, 100)
        self.decoder = nn.Sequential(
            nn.Linear(100, 100),
            nn.Tanh(),
            nn.Linear(100, hp.window),
            nn.Tanh(),
        )
        self.fc_mu_x = nn.Linear(hp.window, hp.window)
        self.fc_var_x = nn.Sequential(
            nn.Linear(hp.window, hp.window), nn.Softplus()
        )
        self.dropout = nn.Dropout(hp.dropout_rate)

    def encode_time(self, x):
        feat = self.timebranch(x)  # (B, 1, emb_dim)
        feat = feat.squeeze(1)
        h_time = self.time_encoder(torch.cat([feat, x.squeeze(1)], dim=1))
        return h_time

    def reparameterize(self, mu, var):
        std = torch.sqrt(1e-7 + var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def decode(self, z, x):
        # z: [B, 2*latent_dim], x: [B, 1, T] 或 [B, T]
        if x.dim() == 3:
            x_flat = x.squeeze(1)  # [B, T]
        else:
            x_flat = x  # [B, T]
        z_cat = torch.cat([z, x_flat], dim=1)  # [B, 2*latent_dim + T]
        h = self.decoder_input(z_cat)
        h = self.decoder(h)
        mu_x = self.fc_mu_x(h)
        var_x = self.fc_var_x(h)
        return mu_x, var_x

    def forward(self, x, mode, y):
        """模型的前向传播
        
        根据不同的模式(训练/测试)执行不同的前向传播流程
        
        Args:
            x: 输入时间序列数据
            mode: 运行模式 ('train'/'valid'/'test')
            y: 数据掩码，标记缺失或异常数据
            
        Returns:
            训练模式: [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss] - 重构参数和损失
            测试模式: MCMC优化后的结果
        """
        if mode == "train" or mode == "valid":
            # 时域和频域分别编码
            h_time = self.encode_time(x)
            mu_t = self.time_fc_mu(h_time)
            var_t = self.time_fc_var(h_time)
            # 重参数化
            z_t = self.reparameterize(mu_t, var_t)
            # 解码
            mu_x, var_x = self.decode(z_t, x)
            rec_x = self.reparameterize(mu_x, var_x)
            # 损失
            loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu_t, var_t, y, z_t)
            # 直接定义一个固定的权重张量
            batch_size = x.shape[0]
            device = x.device
            fixed_weights = torch.tensor([[0.8070, 0.1930]], device=device)
            alphas = fixed_weights.repeat(batch_size, 1) # <--- 使用固定的静态权重
            # return [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss, alphas]
            return [mu_x, var_x, rec_x, mu_t, var_t, loss, alphas]
        else:
            # 测试模式：使用MCMC优化异常检测
            y = y.unsqueeze(1)
            return self.MCMC2(x)

    def MCMC2(self, x):
        origin_x = x.clone()
        for i in range(10):
            h_time = self.encode_time(x)
            mu_t = self.time_fc_mu(h_time)
            var_t = self.time_fc_var(h_time)
            z_t = self.reparameterize(mu_t, var_t)
            mu_x, var_x = self.decode(z_t, x)
            recon = -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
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
        prob_all = 0
        h_time = self.encode_time(x)
        mu_t = self.time_fc_mu(h_time)
        var_t = self.time_fc_var(h_time)
        for i in range(128):
            z_t = self.reparameterize(mu_t, var_t)
            mu_x, var_x = self.decode(z_t, x)
            prob_all += -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
        recon_prob = (prob_all / 128).unsqueeze(1)  # [B, 1, T]
        return x, recon_prob

    def loss_func(self, mu_x, var_x, input, mu, var, y, z, mode="nottrain"):
        if mode == "train":
            self.num_iter += 1
            self.num_iter = self.num_iter % 100
        kld_weight = 0.005
        mu_x = mu_x.squeeze(1)
        var_x = var_x.squeeze(1)
        input = input.squeeze(1)
        recon_loss = torch.mean(
            0.5
            * torch.mean(y * (torch.log(var_x) + (input - mu_x) ** 2 / var_x), dim=1),
            dim=0,
        )
        m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(
            1, self.hp.latent_dim
        )
        kld_loss = torch.mean(
            0.5 * torch.mean(m * (z**2) - torch.log(var) - (z - mu) ** 2 / var, dim=1),
            dim=0,
        )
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