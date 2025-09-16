from pytorch_lightning import LightningModule
from torch.utils.data import DataLoader
from dataset import UniDataset
import argparse
import torch
import os
from torch import optim
from collections import OrderedDict
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import data_augment
from get_f1_score import best_f1, delay_f1, best_f1_without_pointadjust
from torch.utils.data.distributed import DistributedSampler
import warnings
from PoECVAE import PoECVAE
from TimeCVAE import TimeCVAE
from FreqCVAE import FreqCVAE
from GatedPoECVAE import GatedPoECVAE

# 关闭UserWarning
warnings.filterwarnings("ignore", category=UserWarning)

class CVAEModel(LightningModule):
    """
    双Encoder单Decoder CVAE模型的PyTorch Lightning实现
    """
    def __init__(self, hparams):
        super(CVAEModel, self).__init__()
        self.save_hyperparameters()
        self.hp = hparams
        self.__build_model()

    def __build_model(self):
        self.model = PoECVAE(self.hp)
        # self.model = TimeCVAE(self.hp)
        # self.model = FreqCVAE(self.hp)
        # self.model = GatedPoECVAE(self.hp)

    def forward(self, x, mode, mask, t=None, tf=None):
        # PoECVAE.forward的参数是(x, mode, y, t=None, time_features=None)
        return self.model(x, mode, mask, t, tf)

    def loss(self, x, y_all, z_all, t_all=None, tf_all=None, mode="train"):
        y = (y_all[:, -1]).unsqueeze(1)
        mask = torch.logical_not(torch.logical_or(y_all, z_all))
        outputs = self.forward(x, mode, mask, t_all, tf_all)
        if mode == "train" or mode == "valid":
            return outputs[-1]  # 返回loss
        else:
            return outputs

    def training_step(self, data_batch, batch_idx):
        x, y_all, z_all, t_all, tf_all = data_batch  # 接收预处理的时间特征
        x, y_all, z_all, t_all, tf_all = self.batch_data_augmentation(x, y_all, z_all, t_all, tf_all)
        outputs = self.model(x, "train", torch.logical_not(torch.logical_or(y_all, z_all)), t_all, tf_all)
        loss_val = outputs[-2]
        self.log("train_loss", loss_val, on_step=True, on_epoch=True, logger=True, prog_bar=True)
        return {"loss": loss_val}

    def validation_step(self, data_batch, batch_idx):
        x, y_all, z_all, t_all, tf_all = data_batch  # 接收预处理的时间特征
        outputs = self.forward(x, "valid", torch.logical_not(torch.logical_or(y_all, z_all)), t_all, tf_all)
        loss_val = outputs[-2]
        alphas = outputs[-1]
        self.log("val_loss", loss_val, on_step=False, on_epoch=True, logger=True, prog_bar=True)
        return {"val_loss": loss_val, "alphas": alphas}

    def test_step(self, data_batch, batch_idx):
        x, y_all, z_all, t_all, tf_all = data_batch  # 接收预处理的时间特征
        y = (y_all[:, -1]).unsqueeze(1)
        with torch.no_grad():
            test_outputs = self.forward(x, "test", z_all, t_all, tf_all)
            mcmc_output, recon_prob = test_outputs
        recon_prob = recon_prob[:, :, -1]
        return {
            "y": y.cpu(),
            "recon_prob": recon_prob.cpu(),
            "x": x[:, :, -1].cpu(),
        }

    def test_epoch_end(self, outputs):
        y = torch.cat(([x["y"] for x in outputs]), 0)
        recon_prob = torch.cat(([x["recon_prob"] for x in outputs]), 0)
        x_orig = torch.cat(([x["x"] for x in outputs]), 0)
        score = -1 * recon_prob.squeeze(1).cpu().numpy()
        label = y.squeeze(1).cpu().numpy()
        df = pd.DataFrame()
        df["x"] = x_orig.cpu().numpy().reshape(-1)
        df["recon"] = score.reshape(-1)
        df["y"] = y.cpu().numpy().reshape(-1)
        os.makedirs("./npy", exist_ok=True)
        np.save("./npy/score.npy", score)
        np.save("./npy/label.npy", label)
        if self.hp.data_dir == "./data/Yahoo":
            k = 3
        elif self.hp.data_dir == "./data/NAB" or self.hp.data_dir == "./data/new_NAB":
            k = 150
        else:
            k = 7
        auc = roc_auc_score(label, score)
        delay_f1_score, delay_precison, delay_recall, delay_predict = delay_f1(score, label, k)
        best_f1_socre, best_precison, best_recall, best_predict = best_f1(score, label)
        best_f1_socre_, best_precison_, best_recall_, best_predict_ = best_f1_without_pointadjust(score, label)
        df["delay_predict"] = delay_predict
        df["best_predict"] = best_predict
        os.makedirs("./csv", exist_ok=True)
        df.to_csv("./csv/cvae_result.csv", index=False)
        with open(self.hp.save_file, "a") as f:
            result_str = (
                "CVAE Results:\n"
                f"AUC: {auc:.4f}\n"
                f"Best F1: {best_f1_socre:.4f} (Precision: {best_precison:.4f}, Recall: {best_recall:.4f})\n"
                f"Delay F1: {delay_f1_score:.4f} (Precision: {delay_precison:.4f}, Recall: {delay_recall:.4f})\n"
                f"Best F1 without PointAdjust: {best_f1_socre_:.4f} (Precision: {best_precison_:.4f}, Recall: {best_recall_:.4f})\n"
                "--------------------------------------------------\n"
            )
            f.write(result_str)
        self.log("test_auc", auc)
        self.log("test_best_f1", best_f1_socre)
        self.log("test_delay_f1", delay_f1_score)
        print(f"\nTest Results:\n{result_str}")
        return {"auc": auc, "best_f1": best_f1_socre, "delay_f1": delay_f1_score}

    def mydataloader(self, mode):
        # print(f"【{mode}】hp.batch_size = {self.hp.batch_size}")
        # print(f"Trainer world_size = {self.trainer.world_size}")
        dataset = UniDataset(
            self.hp.use_label,
            self.hp.window,
            self.hp.data_dir,
            self.hp.data_name,
            mode,
            self.hp.sliding_window_size,
            data_pre_mode=self.hp.data_pre_mode,
        )
        train_sampler = None
        batch_size = self.hp.batch_size
        try:
            if self.on_gpu:
                train_sampler = DistributedSampler(dataset, rank=self.trainer.proc_rank)
                batch_size = batch_size // self.trainer.world_size
        except Exception as e:
            pass
        # should_shuffle = train_sampler is None
        should_shuffle = False
        # print(should_shuffle)
        if mode == "valid" or mode == "test":
            should_shuffle = False
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=should_shuffle,
            sampler=train_sampler,
            num_workers=self.hp.num_workers,
            drop_last=True
        )
        return loader

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=self.hp.learning_rate)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return [optimizer], [scheduler]

    @staticmethod
    def add_model_specific_args():
        parser = argparse.ArgumentParser()
        # 数据相关参数
        parser.add_argument("--data_name", default="NAB", type=str)
        parser.add_argument("--data_dir", default="./data/NAB/", type=str)
        parser.add_argument("--window", default=64, type=int)
        parser.add_argument("--sliding_window_size", default=1, type=int)
        parser.add_argument("--data_pre_mode", default=0, type=int)
        parser.add_argument("--use_label", default=0, type=int)
        
        # 训练相关参数
        parser.add_argument("--only_test", default=0, type=int)
        # parser.add_argument("--ckpt_path", default=None, type=str)
        parser.add_argument("--max_epoch", default=50, type=int)
        parser.add_argument("--batch_size", default=512, type=int)
        parser.add_argument("--num_workers", default=8, type=int)
        parser.add_argument("--learning_rate", default=0.0005, type=float)
        parser.add_argument("--save_file", default="./result/result_{data_name}.txt", type=str)
        parser.add_argument("--gpu", default=0, type=int)
        parser.add_argument("--eval_all", default=0, type=int)
        
        # 对比学习相关参数
        parser.add_argument("--contrastive_temp", default=0.5, type=float)
        parser.add_argument("--contrastive_weight", default=0.5, type=float)
        parser.add_argument("--use_projection_head", default=1, type=int)
        parser.add_argument("--projection_dim", default=8, type=int)
        
        # 数据增强相关参数
        parser.add_argument("--missing_data_rate", default=0.01, type=float)
        parser.add_argument("--point_ano_rate", default=0.05, type=float)
        parser.add_argument("--seg_ano_rate", default=0.1, type=float)
        
        # 模型结构相关参数
        parser.add_argument("--latent_dim", default=8, type=int)
        parser.add_argument("--condition_emb_dim", default=16, type=int)
        parser.add_argument("--d_model", default=256, type=int)
        parser.add_argument("--d_inner", default=512, type=int)
        parser.add_argument("--n_head", default=8, type=int)
        parser.add_argument("--kernel_size", default=16, type=int)
        parser.add_argument("--stride", default=8, type=int)
        parser.add_argument("--mcmc_rate", default=0.2, type=float)
        parser.add_argument("--mcmc_value", default=-5, type=float)
        parser.add_argument("--mcmc_mode", default=2, type=int)
        parser.add_argument("--dropout_rate", default=0.05, type=float)
        parser.add_argument("--fusion_hidden_dim", default=64, type=int)
        parser.add_argument("--ckpt_path", default='./ckpt/WSD.ckpt', type=str)
        parser.add_argument('--test_csv', type=str, default=None, help='Path to test csv file')
        return parser

    def batch_data_augmentation(self, x, y, z, t, tf):
        if self.hp.point_ano_rate > 0:
            # 使用支持time_features的point_ano函数
            if tf is not None:
                x_a, y_a, z_a, t_a, tf_a = data_augment.point_ano(x, y, z, t, self.hp.point_ano_rate, tf)
            else:
                x_a, y_a, z_a, t_a = data_augment.point_ano(x, y, z, t, self.hp.point_ano_rate)
            
            x = torch.cat((x, x_a), dim=0)
            y = torch.cat((y, y_a), dim=0)
            z = torch.cat((z, z_a), dim=0)
            t = torch.cat((t, t_a), dim=0)
            if tf is not None and tf_a is not None:
                tf = torch.cat((tf, tf_a), dim=0)
                
        if self.hp.seg_ano_rate > 0:
            # 使用支持time_features的seg_ano函数
            if tf is not None:
                x_a, y_a, z_a, t_a, tf_a = data_augment.seg_ano(x, y, z, t, self.hp.seg_ano_rate, method="swap", tf=tf)
            else:
                x_a, y_a, z_a, t_a = data_augment.seg_ano(x, y, z, t, self.hp.seg_ano_rate, method="swap")
            
            x = torch.cat((x, x_a), dim=0)
            y = torch.cat((y, y_a), dim=0)
            z = torch.cat((z, z_a), dim=0)
            t = torch.cat((t, t_a), dim=0)
            if tf is not None and tf_a is not None:
                tf = torch.cat((tf, tf_a), dim=0)
                
        # 使用支持time_features的missing_data_injection函数
        if tf is not None:
            x, y, z, t, tf = data_augment.missing_data_injection(x, y, z, t, self.hp.missing_data_rate, tf)
        else:
            x, y, z, t = data_augment.missing_data_injection(x, y, z, t, self.hp.missing_data_rate)
        
        return x, y, z, t, tf