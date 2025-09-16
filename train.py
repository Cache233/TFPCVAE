import os
import logging
import numpy as np
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from model import CVAEModel
from pytorch_lightning.loggers import TensorBoardLogger
import argparse

# 设置随机种子以确保结果可复现
SEED = 8
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

# 创建TensorBoard日志记录器
logger = TensorBoardLogger(name="contrastive_logs", save_dir="./")

def main(hparams):
    """主函数：加载模型、设置回调函数、初始化训练器并进行训练、验证和测试"""
    print("加载对比学习CVAE模型...")
    model = CVAEModel(hparams)
    print("模型构建完成")
    
    # 设置早停回调，当验证损失不再改善时停止训练
    early_stop = EarlyStopping(
        monitor="val_loss",  # 监控验证损失
        patience=5,         # 容忍5个epoch没有改善
        verbose=True,       # 打印早停信息
        mode="min"          # 寻找最小损失
    )
    
    # 设置模型检查点回调，保存最佳模型
    checkpoint = ModelCheckpoint(
        dirpath="./contrastive_ckpt/",         # 检查点保存目录
        filename="contrastive_{}".format(hparams.data_name),  # 文件名格式
        monitor="val_loss",  # 监控验证损失
        mode="min"           # 寻找最小损失
    )
    
    # 创建目录
    os.makedirs("./contrastive_ckpt/", exist_ok=True)
    os.makedirs("./result/", exist_ok=True)
    
    # 初始化PyTorch Lightning训练器
    trainer = Trainer(
        max_epochs=hparams.max_epoch,          # 最大训练轮数
        callbacks=[early_stop, checkpoint],   # 回调函数
        logger=logger,                        # 日志记录器
        accelerator="gpu",                    # 使用GPU加速
        gpus=[hparams.gpu],                   # 指定GPU设备
        check_val_every_n_epoch=1,            # 每个epoch后进行验证
        gradient_clip_algorithm="value",      # 梯度裁剪算法
        gradient_clip_val=2,                  # 梯度裁剪值
    )
    
    print("开始训练...")
    
    # 获取训练集和验证集数据加载器
    train_loader = model.mydataloader("train")
    val_loader = model.mydataloader("valid")
    
    # 训练模型
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    
    # 在测试集上评估模型
    print("在测试集上评估最佳模型...")
    trainer.test(model, dataloaders=model.mydataloader("test"))
    
    print(f"训练完成! 可通过以下命令查看TensorBoard日志:")
    print(f"tensorboard --logdir {os.getcwd()}/contrastive_logs")
    print(f"然后在浏览器中访问 http://localhost:6006")

if __name__ == "__main__":
    # 获取命令行参数
    parser = CVAEModel.add_model_specific_args()
    hyperparams = parser.parse_args()
    
    print(f"开始运行对比学习CVAE时序异常检测...")
    
    # 如果只进行测试
    if hyperparams.only_test == 1 and hyperparams.ckpt_path is not None:
        print(f"加载已训练模型进行测试: {hyperparams.ckpt_path}")
        model = CVAEModel.load_from_checkpoint(checkpoint_path=hyperparams.ckpt_path)
        trainer = Trainer(accelerator="gpu", devices=1)
        trainer.test(model, dataloaders=model.mydataloader("test"))
    else:
        # 训练、验证和测试模型
        main(hyperparams) 