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
### Analysis of the Role of Different Model Components on Specific Anomaly Types

#### Contributions of the Time Domain Branch (TimeBranch/LTDB)

**Anomaly types where the Time Domain Branch is particularly effective:**

1. **Trend Anomalies** (Yahoo Dataset)
   - **Performance**: On the Yahoo dataset, using only the Time Domain Branch (LTDB) yields an F1 score of 0.885, slightly outperforming the Frequency Domain Branch (FDB) at 0.881.
   - **Reason**: The Time Domain Branch captures long-term temporal dependencies through LSTM, enabling it to recognize sudden changes in trends.
   - **Case**: In the Yahoo dataset, when data exhibits long-term upward or downward trends, the time domain branch captures these pattern shifts via its memory mechanism.

2. **Smoothness Anomalies** (Yahoo Dataset)
   - **Performance**: The Yahoo dataset has extremely low smoothness and high data volatility.
   - **Reason**: The Time Domain Branch can capture local fluctuation patterns, identifying abnormal volatility within otherwise smooth data.
   - **Case**: When a normally smooth time series suddenly experiences violent fluctuations, the time domain branch identifies the anomaly through local pattern matching.

3. **Spike Anomalies** (NAB, WSD Datasets)
   - **Performance**: On the NAB and WSD datasets, the time domain branch effectively captures short-term mutations.
   - **Reason**: The short-term memory mechanism of the LSTM is capable of identifying sudden changes in numerical values.
   - **Case**: A single-point anomalous spike is recognized by the time domain branch as inconsistent with historical patterns.

**Scenarios where the Time Domain Branch contributes less:**

- **Periodic Anomalies** (KPI Dataset): KPI data possesses extremely high autocorrelation and low trend intensity, with periodicity as its primary characteristic. When used alone, the Time Domain Branch achieves an F1 of only 0.884, lower than the FDB's 0.901.

---

#### Contributions of the Frequency Domain Branch (FreqBranch/FDB)

**Anomaly types where the Frequency Domain Branch is particularly effective:**

1. **Periodic Anomalies** (KPI Dataset)
   - **Performance**: On the KPI dataset, using only the Frequency Domain Branch yields an F1 score of 0.901, significantly better than the Time Domain Branch's 0.884.
   - **Reason**: The frequency domain branch captures frequency components through Wavelet Transform, allowing it to detect disruptions in periodic patterns.
   - **Case**: When the frequency components of a periodic signal change (e.g., phase shifts or frequency variations), the frequency domain branch identifies the anomaly through spectral analysis.

2. **Frequency Domain Anomalies** (KPI Dataset)
   - **Performance**: The KPI dataset has the highest frequency domain entropy (9.2629), indicating complex frequency components.
   - **Reason**: Specifically designed to capture frequency domain features, this branch can identify abnormal changes in frequency distribution.
   - **Case**: When the frequency distribution pattern of normal data is disrupted (e.g., appearance of new frequency components or disappearance of major ones), the frequency domain branch identifies it effectively.

**Scenarios where the Frequency Domain Branch contributes less:**

- **Trend Anomalies** (Yahoo Dataset): The Yahoo dataset has very high trend intensity, but the FDB alone achieves an F1 of 0.881, slightly lower than the LTDB's 0.885. This is because trend anomalies are primarily reflected in the time domain rather than the frequency domain.

---

#### Contributions of the PoE (Product of Experts) Fusion Mechanism

**Anomaly types where PoE Fusion is particularly effective:**

1. **Mixed Anomalies** (All Datasets)
   - **Performance**: PoE fusion brings performance gains across all datasets.
   - **Reason**: PoE fusion integrates time and frequency domain information at the probability distribution level. When an anomaly affects both domains simultaneously, the fusion mechanism provides more accurate detection.
   - **Case**: When an anomaly disrupts both the periodic pattern (frequency) and the local trend (time), PoE fusion leverages both information sources.

2. **Complex Anomalies** (Yahoo, WSD Datasets)
   - **Performance**: The gains from PoE fusion are most significant on the Yahoo and WSD datasets.
   - **Reason**: These datasets feature complex characteristics (high trend intensity + periodicity), requiring complementary information from both domains.
   - **Case**: In the Yahoo dataset, anomalies may manifest as both trend changes and frequency component shifts; PoE fusion adaptively merges these two types of information.

3. **Subtle Anomalies** (KPI Dataset)
   - **Performance**: Even on the KPI dataset (where the frequency domain branch is already strong), PoE fusion still provides an uplift.
   - **Reason**: PoE fusion captures subtle patterns that might be missed by a single branch.
   - **Case**: When an anomaly is very slight and only affects either the time or frequency domain, PoE fusion can still capture these minute changes through probabilistic integration.
   
## 📚 Dataset Source

The datasets used in this project are referenced from the FCVAE project, which has been accepted by the WWW 2024 conference. FCVAE proposes a frequency-conditioned variational autoencoder structure for time series anomaly detection.
For more details, visit: [FCVAE GitHub Repository](https://github.com/CSTCloudOps/FCVAE)
