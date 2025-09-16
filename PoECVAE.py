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
        self.joint_fc_mu = nn.Linear(2 * 100, hp.latent_dim)
        self.joint_fc_var = nn.Sequential(
            nn.Linear(2 * 100, hp.latent_dim),
            nn.Softplus(),
        )
        self.timebranch = TimeBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        self.freqbranch = FreqBranch(window_size=hp.window, hidden_dim=hp.condition_emb_dim)
        decoder_in_dim = 2 * (hp.latent_dim + hp.condition_emb_dim)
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
        feat_time = self.timebranch(x, t, time_features)
        feat_time = feat_time.squeeze(1)
        h_time = self.time_encoder(torch.cat([feat_time, x.squeeze(1)], dim=1))
        return feat_time, h_time

    def encode_freq(self, x):
        feat_freq = self.freqbranch(x)
        feat_freq = feat_freq.squeeze(1)
        h_freq = self.freq_encoder(torch.cat([feat_freq, x.squeeze(1)], dim=1))
        return feat_freq, h_freq

    def reparameterize(self, mu, var):
        std = torch.sqrt(1e-7 + var)
        eps = torch.randn_like(std)
        return eps * std + mu

    def decode(self, z, h_time, h_freq):
        z_cat = torch.cat([z, h_time, h_freq], dim=1)
        h = self.decoder_input(z_cat)
        h = self.decoder(h)
        mu_x = self.fc_mu_x(h)
        var_x = self.fc_var_x(h)
        return mu_x, var_x
    
    def poe(self, mu_list, var_list):
        var_stack = torch.stack(var_list, dim=0)
        mu_stack = torch.stack(mu_list, dim=0)
        var_poe = 1.0 / torch.sum(1.0 / var_stack, dim=0)
        mu_poe = var_poe * torch.sum(mu_stack / var_stack, dim=0)
        var_poe = var_poe * 0.1
        return mu_poe, var_poe

    def forward(self, x, mode, y, t=None, time_features=None):
        if mode == "train" or mode == "valid":
            feat_time, h_time = self.encode_time(x, t, time_features)
            feat_freq, h_freq = self.encode_freq(x)
            mu_t = self.time_fc_mu(h_time)
            var_t = self.time_fc_var(h_time)
            mu_f = self.freq_fc_mu(h_freq)
            var_f = self.freq_fc_var(h_freq)
            batch_size = x.size(0)
            latent_dim = self.hp.latent_dim
            use_cuda = x.is_cuda
            mu_prior, var_prior = prior_expert((batch_size, latent_dim), use_cuda=use_cuda)
            mu_list = [mu_t, mu_f, mu_prior]
            var_list = [var_t, var_f, var_prior]
            mu_poe, var_poe = self.poe(mu_list, var_list)
            z_poe = self.reparameterize(mu_poe, var_poe)
            mu_x, var_x = self.decode(z_poe, feat_time, feat_freq)
            rec_x = self.reparameterize(mu_x, var_x)
            loss = self.loss_func(mu_x, var_x, x.squeeze(1), mu_poe, var_poe, y, z_poe)
            
            return [mu_x, var_x, rec_x, mu_t, var_t, mu_f, var_f, loss]
        else:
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
            mu_x, var_x = self.decode(z_poe, feat_time, feat_freq)
            prob_all += -0.5 * (torch.log(var_x) + (origin_x.squeeze(1) - mu_x) ** 2 / var_x)
        recon_prob = (prob_all / 128).unsqueeze(1)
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