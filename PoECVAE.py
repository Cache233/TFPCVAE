import torch
import numpy as np
import math
from torch import nn
from torch.nn import functional as F
import pywt
from TimeBranch import TimeBranch
from FreqBranch import FreqBranch

def prior_expert(size, use_cuda=False):
    mu = torch.zeros(size)
    logvar = torch.zeros(size)
    var = torch.exp(logvar)
    if use_cuda:
        mu, var = mu.cuda(), var.cuda()
    return mu, var


class PoECVAE(nn.Module):
    def __init__(
        self,
        hp,
        gamma: float = 1000.0,
        max_capacity: int = 25,
        Capacity_max_iter: int = 1e5,
        loss_type: str = "C",
    ):
        super(PoECVAE, self).__init__()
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
        # 频域Encoder
        self.freq_encoder = nn.Sequential(
            nn.Linear(hp.condition_emb_dim + hp.window, 100),
            nn.Tanh(),
            nn.Linear(100, 100),
            nn.Tanh(),
        )
        self.freq_fc_mu = nn.Linear(100, hp.latent_dim)
        self.freq_fc_var = nn.Sequential(
            nn.Linear(100, hp.latent_dim),
            nn.Softplus(),
        )
        # 联合Encoder mu和var
        self.joint_fc_mu = nn.Linear(2 * 100, hp.latent_dim)
        self.joint_fc_var = nn.Sequential(
            nn.Linear(2 * 100, hp.latent_dim),
            nn.Softplus(),
        )
        # 特征提取分支
        self.timebranch = TimeBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        self.freqbranch = FreqBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        # 单一Decoder，输入为拼接后的隐变量
        # decoder_in_dim = 2 * hp.latent_dim + hp.window
        # decoder_in_dim = hp.latent_dim + hp.window
        decoder_in_dim = 2 * (hp.latent_dim + hp.condition_emb_dim)  # z + h_time + h_freq = 32 + 200 = 232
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

    def encode_time(self, x, t=None, time_features=None):
        feat_time = self.timebranch(x, t, time_features)  # (B, 1, emb_dim)
        feat_time = feat_time.squeeze(1)
        # h = self.time_encoder(feat)
        # print(feat_time.shape)
        # print(x.shape)
        h_time = self.time_encoder(torch.cat([feat_time, x.squeeze(1)], dim=1))
        # mu = self.time_fc_mu(h_time)
        # var = self.time_fc_var(h_time)
        return feat_time, h_time

    def encode_freq(self, x):
        feat_freq = self.freqbranch(x)  # (B, 1, emb_dim)
        feat_freq = feat_freq.squeeze(1)
        # h = self.freq_encoder(feat)
        h_freq = self.freq_encoder(torch.cat([feat_freq, x.squeeze(1)], dim=1))
        # mu = self.freq_fc_mu(h_freq)
        # var = self.freq_fc_var(h_freq)
        return feat_freq, h_freq

    def reparameterize(self, mu, var):
        std = torch.sqrt(1e-7 + var)
        eps = torch.randn_like(std)
        return eps * std + mu

    # def decode(self, z, x):
    #     # z: [B, 2*latent_dim], x: [B, 1, T] 或 [B, T]
    #     if x.dim() == 3:
    #         x_flat = x.squeeze(1)  # [B, T]
    #     else:
    #         x_flat = x  # [B, T]
    #     z_cat = torch.cat([z, x_flat], dim=1)  # [B, 2*latent_dim + T]
    #     h = self.decoder_input(z_cat)
    #     h = self.decoder(h)
    #     mu_x = self.fc_mu_x(h)
    #     var_x = self.fc_var_x(h)
    #     return mu_x, var_x

    def decode(self, z, h_time, h_freq):
        """
        z: [B, 2*latent_dim]
        h_time: [B, 100]
        h_freq: [B, 100]
        """
        # 将 z, h_time, 和 h_freq 拼接
        z_cat = torch.cat([z, h_time, h_freq], dim=1)  # [B, 2*latent_dim + 200]
        h = self.decoder_input(z_cat)
        h = self.decoder(h)
        mu_x = self.fc_mu_x(h)
        var_x = self.fc_var_x(h)
        return mu_x, var_x
    
    def poe(self, mu_list, var_list):
        """
        mu_list, var_list: list of [batch, latent_dim]，每个元素分别是一个专家的均值和方差
        返回poe合成后的均值和方差 [batch, latent_dim]
        """
        var_stack = torch.stack(var_list, dim=0)  # [n_expert, batch, latent_dim]
        mu_stack = torch.stack(mu_list, dim=0)    # [n_expert, batch, latent_dim]
        # 逐元素计算poe方差
        var_poe = 1.0 / torch.sum(1.0 / var_stack, dim=0)  # [batch, latent_dim]
        # 逐元素计算poe均值
        mu_poe = var_poe * torch.sum(mu_stack / var_stack, dim=0)  # [batch, latent_dim]
        var_poe = var_poe * 0.1
        return mu_poe, var_poe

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
            训练模式: [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss] - 重构参数和损失
            测试模式: MCMC优化后的结果
        """
        if mode == "train" or mode == "valid":
            # 时域和频域分别编码
            feat_time, h_time = self.encode_time(x, t, time_features)
            feat_freq, h_freq = self.encode_freq(x)
            mu_t = self.time_fc_mu(h_time)
            var_t = self.time_fc_var(h_time)
            mu_f = self.freq_fc_mu(h_freq)
            var_f = self.freq_fc_var(h_freq)
            # 以encode_time和encode_freq为例，假设mu_t, var_t, mu_f, var_f已获得
            # 这里仅示例如何拼入prior
            # mu_t, var_t: [B, latent_dim]
            # mu_f, var_f: [B, latent_dim]
            # 获取prior专家
            batch_size = x.size(0)
            latent_dim = self.hp.latent_dim
            use_cuda = x.is_cuda
            mu_prior, var_prior = prior_expert((batch_size, latent_dim), use_cuda=use_cuda)
            # 拼接所有专家
            mu_list = [mu_t, mu_f, mu_prior]
            var_list = [var_t, var_f, var_prior]
            mu_poe, var_poe = self.poe(mu_list, var_list)
            # mu_poe, var_poe = self.poe([mu_t], [var_t])
            # z_t = self.reparameterize(mu_t, var_t)
            # z_f = self.reparameterize(mu_f, var_f)
            
            # h_joint = torch.cat([h_time, h_freq], dim=1)
            # mu_joint = self.joint_fc_mu(h_joint)
            # var_joint = self.joint_fc_var(h_joint)
            # z_joint = self.reparameterize(mu_joint, var_joint)

            # 拼接隐变量
            # z = torch.cat([z_t, z_f], dim=1)
            z_poe = self.reparameterize(mu_poe, var_poe)
            # 解码
            # mu_x, var_x = self.decode(z_joint, x)
            # mu_x, var_x = self.decode(z_poe, x)
            mu_x, var_x = self.decode(z_poe, feat_time, feat_freq)
            rec_x = self.reparameterize(mu_x, var_x)
            # 损失
            loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu_poe, var_poe, y, z_poe)
            
            # 直接定义一个固定的权重张量
            batch_size = x.shape[0]
            device = x.device
            fixed_weights = torch.tensor([[0.8070, 0.1930]], device=device)
            alphas = fixed_weights.repeat(batch_size, 1) # <--- 使用固定的静态权重
            return [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss, alphas]
            # loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu_t, var_t, mu_f, var_f, y, z_t, z_f)
            # return [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss]
            # loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu_joint, var_joint, y, z_joint)
            # return [mu_x, var_x, rec_x, mu_joint, var_joint, loss]
        else:
            # 测试模式：使用MCMC优化异常检测
            y = y.unsqueeze(1)
            return self.MCMC2(x, t, time_features)

    def MCMC2(self, x, t=None, time_features=None):
        origin_x = x.clone()
        for i in range(10):
            feat_time, h_time = self.encode_time(x, t, time_features)
            feat_freq, h_freq = self.encode_freq(x)
            mu_t = self.time_fc_mu(h_time)
            var_t = self.time_fc_var(h_time)
            mu_f = self.freq_fc_mu(h_freq)
            var_f = self.freq_fc_var(h_freq)
            mu_poe, var_poe = self.poe([torch.cat([mu_t, mu_f], dim=1)], [torch.cat([var_t, var_f], dim=1)])
            z_poe = self.reparameterize(mu_poe, var_poe)
            # mu_x, var_x = self.decode(z_poe, x)
            mu_x, var_x = self.decode(z_poe, feat_time, feat_freq)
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
        feat_time, h_time = self.encode_time(x, t, time_features)
        feat_freq, h_freq = self.encode_freq(x)
        mu_t = self.time_fc_mu(h_time)
        var_t = self.time_fc_var(h_time)
        mu_f = self.freq_fc_mu(h_freq)
        var_f = self.freq_fc_var(h_freq)
        mu_poe, var_poe = self.poe([torch.cat([mu_t, mu_f], dim=1)], [torch.cat([var_t, var_f], dim=1)])
        for i in range(128):
            z_poe = self.reparameterize(mu_poe, var_poe)
            # mu_x, var_x = self.decode(z_poe, x)
            mu_x, var_x = self.decode(z_poe, feat_time, feat_freq)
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
        recon_loss_poe = torch.mean(
            0.5
            * torch.mean(y * (torch.log(var_x) + (input - mu_x) ** 2 / var_x), dim=1),
            dim=0,
        )
        recon_loss = recon_loss_poe
        m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(
            1, 2 * self.hp.latent_dim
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
    
    # def MCMC2(self, x):
    #     origin_x = x.clone()
    #     for i in range(10):
    #         h_time = self.encode_time(x)
    #         h_freq = self.encode_freq(x)
    #         mu_t = self.time_fc_mu(h_time)
    #         var_t = self.time_fc_var(h_time)
    #         mu_f = self.freq_fc_mu(h_freq)
    #         var_f = self.freq_fc_var(h_freq)
    #         z_t = self.reparameterize(mu_t, var_t)
    #         z_f = self.reparameterize(mu_f, var_f)
    #         z = torch.cat([z_t, z_f], dim=1)
    #         mu_x, var_x = self.decode(z, x)
    #         recon = -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
    #         temp = (
    #             torch.from_numpy(np.percentile(recon.cpu(), self.hp.mcmc_rate, axis=-1))
    #             .unsqueeze(1)
    #             .repeat(1, self.hp.window)
    #         ).to(x.device)
    #         if self.hp.mcmc_mode == 0:
    #             l = (temp < recon).int()
    #             x = mu_x * (1 - l) + origin_x.squeeze(1) * l
    #         if self.hp.mcmc_mode == 1:
    #             l = (self.hp.mcmc_value < recon).int()
    #             x = origin_x.squeeze(1) * l + mu_x * (1 - l)
    #         if self.hp.mcmc_mode == 2:
    #             l = torch.ones_like(origin_x.squeeze(1))
    #             l[:, -1] = 0
    #             x = origin_x.squeeze(1) * l + (1 - l) * mu_x
    #         x = x.unsqueeze(1)
    #     prob_all = 0
    #     h_time = self.encode_time(x)
    #     h_freq = self.encode_freq(x)
    #     mu_t = self.time_fc_mu(h_time)
    #     var_t = self.time_fc_var(h_time)
    #     mu_f = self.freq_fc_mu(h_freq)
    #     var_f = self.freq_fc_var(h_freq)
    #     for i in range(128):
    #         z_t = self.reparameterize(mu_t, var_t)
    #         z_f = self.reparameterize(mu_f, var_f)
    #         z = torch.cat([z_t, z_f], dim=1)
    #         mu_x, var_x = self.decode(z, origin_x)
    #         prob_all += -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
    #     recon_prob = (prob_all / 128).unsqueeze(1)  # [B, 1, T]
    #     return x, recon_prob
    
    # def loss_func(self, mu_x, var_x, input, mu_t, var_t, mu_f, var_f, y, z_t, z_f, mode="nottrain"):
    #     if mode == "train":
    #         self.num_iter += 1
    #         self.num_iter = self.num_iter % 100
    #     kld_weight = 0.005
    #     mu_x = mu_x.squeeze(1) if mu_x.dim() == 3 else mu_x
    #     var_x = var_x.squeeze(1) if var_x.dim() == 3 else var_x
    #     input = input.squeeze(1) if input.dim() == 3 else input
    #     recon_loss = torch.mean(
    #         0.5 * torch.mean(y * (torch.log(var_x) + (input - mu_x) ** 2 / var_x), dim=1),
    #         dim=0,
    #     )
    #     # m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(1, self.hp.latent_dim)
    #     # # KL散度分别对时域和频域
    #     # kld_loss_t = torch.mean(
    #     #     0.5 * torch.mean(m * (z_t ** 2) - torch.log(var_t) - (z_t - mu_t) ** 2 / var_t, dim=1),
    #     #     dim=0,
    #     # )
    #     # kld_loss_f = torch.mean(
    #     #     0.5 * torch.mean(m * (z_f ** 2) - torch.log(var_f) - (z_f - mu_f) ** 2 / var_f, dim=1),
    #     #     dim=0,
    #     # )
        
    #     m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(1, 2 * self.hp.latent_dim)
    #     # 对合并后的隐空间（z = [z_t, z_f]）计算KL散度
    #     z = torch.cat([z_t, z_f], dim=1)
    #     mu = torch.cat([mu_t, mu_f], dim=1)
    #     var = torch.cat([var_t, var_f], dim=1)
    #     # 这里假设先验分布为标准正态分布 N(0, I)
    #     # KL散度公式: 0.5 * sum(1 + log(var) - mu^2 - var)
    #     kld_loss_joint = torch.mean(
    #         0.5 * torch.mean(m * (z ** 2) - torch.log(var) - (z - mu) ** 2 / var, dim=1),
    #         dim=0,
    #     )
        
    #     # kld_loss = kld_loss_t + kld_loss_f + kld_loss_joint
    #     kld_loss = kld_loss_joint
    #     if self.loss_type == "B":
    #         self.C_max = self.C_max.to(input.device)
    #         C = torch.clamp(self.C_max / self.C_stop_iter * self.num_iter, 0, self.C_max.data[0])
    #         loss = recon_loss + self.gamma * kld_weight * (kld_loss - C).abs()
    #     elif self.loss_type == "C":
    #         loss = recon_loss + kld_loss
    #     elif self.loss_type == "D":
    #         loss = recon_loss + self.num_iter / 100 * kld_loss
    #     else:
    #         raise ValueError("Undefined loss type.")
    #     return loss
    
    # def MCMC2(self, x):
    #     origin_x = x.clone()
    #     for i in range(10):
    #         h_time = self.encode_time(x)
    #         h_freq = self.encode_freq(x)
    #         h_joint = torch.cat([h_time, h_freq], dim=1)
    #         mu_joint = self.joint_fc_mu(h_joint)
    #         var_joint = self.joint_fc_var(h_joint)
    #         z_joint = self.reparameterize(mu_joint, var_joint)
    #         mu_x, var_x = self.decode(z_joint, x)
    #         recon = -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
    #         temp = (
    #             torch.from_numpy(np.percentile(recon.cpu(), self.hp.mcmc_rate, axis=-1))
    #             .unsqueeze(1)
    #             .repeat(1, self.hp.window)
    #         ).to(x.device)
    #         if self.hp.mcmc_mode == 0:
    #             l = (temp < recon).int()
    #             x = mu_x * (1 - l) + origin_x.squeeze(1) * l
    #         if self.hp.mcmc_mode == 1:
    #             l = (self.hp.mcmc_value < recon).int()
    #             x = origin_x.squeeze(1) * l + mu_x * (1 - l)
    #         if self.hp.mcmc_mode == 2:
    #             l = torch.ones_like(origin_x.squeeze(1))
    #             l[:, -1] = 0
    #             x = origin_x.squeeze(1) * l + (1 - l) * mu_x
    #         x = x.unsqueeze(1)
    #     prob_all = 0
    #     h_time = self.encode_time(x)
    #     h_freq = self.encode_freq(x)
    #     h_joint = torch.cat([h_time, h_freq], dim=1)
    #     mu_joint = self.joint_fc_mu(h_joint)
    #     var_joint = self.joint_fc_var(h_joint)
    #     for i in range(128):
    #         z_joint = self.reparameterize(mu_joint, var_joint)
    #         mu_x, var_x = self.decode(z_joint, origin_x)
    #         prob_all += -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
    #     recon_prob = (prob_all / 128).unsqueeze(1)  # [B, 1, T]
    #     return x, recon_prob

    # def loss_func(self, mu_x, var_x, input, mu_joint, var_joint, y, z_joint, mode="nottrain"):
    #     if mode == "train":
    #         self.num_iter += 1
    #         self.num_iter = self.num_iter % 100
    #     kld_weight = 0.005
    #     mu_x = mu_x.squeeze(1) if mu_x.dim() == 3 else mu_x
    #     var_x = var_x.squeeze(1) if var_x.dim() == 3 else var_x
    #     input = input.squeeze(1) if input.dim() == 3 else input
    #     recon_loss = torch.mean(
    #         0.5 * torch.mean(y * (torch.log(var_x) + (input - mu_x) ** 2 / var_x), dim=1),
    #         dim=0,
    #     )
    #     m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(1, self.hp.latent_dim)
    #     # KL散度分别对时域和频域
    #     # kld_loss_t = torch.mean(
    #     #     0.5 * torch.mean(m * (z_t ** 2) - torch.log(var_t) - (z_t - mu_t) ** 2 / var_t, dim=1),
    #     #     dim=0,
    #     # )
    #     # kld_loss_f = torch.mean(
    #     #     0.5 * torch.mean(m * (z_f ** 2) - torch.log(var_f) - (z_f - mu_f) ** 2 / var_f, dim=1),
    #     #     dim=0,
    #     # )
        
    #     # m = (torch.sum(y, dim=1, keepdim=True) / self.hp.window).repeat(1, 2 * self.hp.latent_dim)
    #     # 对合并后的隐空间（z = [z_t, z_f]）计算KL散度
    #     # z = torch.cat([z_t, z_f], dim=1)
    #     # mu = torch.cat([mu_t, mu_f], dim=1)
    #     # var = torch.cat([var_t, var_f], dim=1)
    #     # 这里假设先验分布为标准正态分布 N(0, I)
    #     # KL散度公式: 0.5 * sum(1 + log(var) - mu^2 - var)
    #     kld_loss_joint = torch.mean(
    #         0.5 * torch.mean(m * (z_joint ** 2) - torch.log(var_joint) - (z_joint - mu_joint) ** 2 / var_joint, dim=1),
    #         dim=0,
    #     )
        
    #     # kld_loss = kld_loss_t + kld_loss_f + kld_loss_joint
    #     kld_loss = kld_loss_joint
    #     if self.loss_type == "B":
    #         self.C_max = self.C_max.to(input.device)
    #         C = torch.clamp(self.C_max / self.C_stop_iter * self.num_iter, 0, self.C_max.data[0])
    #         loss = recon_loss + self.gamma * kld_weight * (kld_loss - C).abs()
    #     elif self.loss_type == "C":
    #         loss = recon_loss + kld_loss
    #     elif self.loss_type == "D":
    #         loss = recon_loss + self.num_iter / 100 * kld_loss
    #     else:
    #         raise ValueError("Undefined loss type.")
    #     return loss
