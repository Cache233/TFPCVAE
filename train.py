import os
import logging
import numpy as np
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from model import CVAEModel
from pytorch_lightning.loggers import TensorBoardLogger
import argparse

SEED = 8
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

logger = TensorBoardLogger(name="contrastive_logs", save_dir="./")

def main(hparams):
    print("Loading contrastive learning CVAE model...")
    model = CVAEModel(hparams)
    print("Model building completed")
    
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        verbose=True,
        mode="min"
    )
    
    checkpoint = ModelCheckpoint(
        dirpath="./contrastive_ckpt/",
        filename="contrastive_{}".format(hparams.data_name),
        monitor="val_loss",
        mode="min"
    )
    
    os.makedirs("./contrastive_ckpt/", exist_ok=True)
    os.makedirs("./result/", exist_ok=True)
    
    trainer = Trainer(
        max_epochs=hparams.max_epoch,
        callbacks=[early_stop, checkpoint],
        logger=logger,
        accelerator="gpu",
        gpus=[hparams.gpu],
        check_val_every_n_epoch=1,
        gradient_clip_algorithm="value",
        gradient_clip_val=2,
    )
    
    print("Starting training...")
    
    train_loader = model.mydataloader("train")
    val_loader = model.mydataloader("valid")
    
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    
    print("Evaluating the best model on test set...")
    trainer.test(model, dataloaders=model.mydataloader("test"))
    
    print(f"Training completed! View TensorBoard logs with:")
    print(f"tensorboard --logdir {os.getcwd()}/contrastive_logs")
    print(f"Then visit http://localhost:6006 in your browser")

if __name__ == "__main__":
    parser = CVAEModel.add_model_specific_args()
    hyperparams = parser.parse_args()
    
    if hyperparams.only_test == 1 and hyperparams.ckpt_path is not None:
        print(f"Loading trained model for testing: {hyperparams.ckpt_path}")
        model = CVAEModel.load_from_checkpoint(checkpoint_path=hyperparams.ckpt_path)
        trainer = Trainer(accelerator="gpu", devices=1)
        trainer.test(model, dataloaders=model.mydataloader("test"))
    else:
        main(hyperparams)