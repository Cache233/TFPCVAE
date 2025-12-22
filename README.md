# TFPCVAE

## 📝 Code Description

TFPCVAE is a time series anomaly detection model based on Conditional Variational Autoencoder (CVAE), combining time-domain and frequency-domain features for anomaly detection.

The project includes the following main files/folders:

- **train.py**: Main Python file for model training and testing.
- **model.py**: Model definition file containing training, validation, and testing logic.
- **PoECVAE.py**: Product of Experts CVAE model implementation.
- **TimeBranch.py**: Time-domain feature extraction branch.
- **FreqBranch.py**: Frequency-domain feature extraction branch.
- **dataset.py**: Dataset loading and preprocessing.
- **datapreprocess.py**: Data preprocessing tools.
- **data_augment.py**: Data augmentation methods.
- **get_f1_score.py**: Evaluation metrics calculation.
- **TimestampEmbedding.py**: Timestamp embedding.
- **ckpt/**: Model weights folder.
- **csv/**: CSV data folder.
- **npy/**: NumPy data folder.
- **logs/**: Log folder.

## ⚡ Quick Start

1. Install Python 3.12.3, PyTorch 2.3.0
2. Extract datasets to the dataset folder, all datasets are pre-processed
3. Train and evaluate the model, you can run the script directly:
```bash
bash run.sh
```

## 🔧 Parameter Settings

Main parameter descriptions:

- **data_name**: Dataset name (NAB, Yahoo, WSD, AIOPS, etc.)
- **data_dir**: Dataset path
- **window**: Time window size
- **sliding_window_size**: Sliding window size
- **batch_size**: Batch size
- **max_epoch**: Maximum training epochs
- **learning_rate**: Learning rate
- **latent_dim**: Latent space dimension
- **condition_emb_dim**: Condition embedding dimension
- **kernel_size**: Convolution kernel size
- **stride**: Convolution stride
- **dropout_rate**: Dropout rate

## 📊 Model Structure

TFPCVAE model contains the following main components:

1. **Time-domain Feature Extraction Branch (TimeBranch)**:

2. **Frequency-domain Feature Extraction Branch (FreqBranch)**:

3. **Product of Experts CVAE (PoECVAE)**:

4. **Training Process**:
   - Using PyTorch Lightning framework
   - Supporting early stopping and model checkpoints
   - Providing TensorBoard visualization

## 📈 Results and Qualitative analysis

The model has been evaluated on multiple public datasets, including NAB, Yahoo, WSD, and KPI.

## 📚 Dataset Source

The datasets used in this project are referenced from the FCVAE project, which has been accepted by the WWW 2024 conference. FCVAE proposes a frequency-conditioned variational autoencoder structure for time series anomaly detection.
For more details, visit: [FCVAE GitHub Repository](https://github.com/CSTCloudOps/FCVAE)
