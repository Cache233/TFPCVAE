import torch
import torch.utils.data
import logging
import numpy as np
import pandas as pd
import os
import datetime
import datapreprocess

class UniDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        use_label,
        window,
        data_dir,
        data_name,
        mode,
        sliding_window_size,
        data_pre_mode=0,
    ):
        self.window = window
        self.data_dir = data_dir
        # self.data_dir = "./data/test/1727859"
        self.data_name = data_name
        # print(self.data_dir)
        file_list = os.listdir(self.data_dir)
        # print(file_list)
        value_all = []
        label_all = []
        missing_all = []
        timestamp_all = []
        time_features_all = []  # 存储预处理的时间特征
        self.len = 0
        self.sample_num = 0
        for file in file_list:
            # print(file)
            file_path = os.path.join(self.data_dir, file)
            df = pd.read_csv(file_path)
            df_train = df[: int(0.35 * len(df))]
            df_train = df_train.bfill()
            train_value = np.asarray(df_train["value"])
            train_label = np.asarray(df_train["label"])
            train_value = train_value[np.where(train_label == 0)[0]]
            train_max = train_value.max()
            train_min = train_value.min()
            if mode == "train":
                df = df[: int(0.7 * len(df))]
            elif mode == "valid":
                df = df[int(0.7 * len(df)) : int(0.8 * len(df))]
                # df = df[int(0.7 * len(df)) :]
            elif mode == "test":
                # df = df[int(0.7 * len(df)) :]
                df = df[int(0.8 * len(df)) :]
            timestamp, missing, (value, label) = datapreprocess.complete_timestamp(
                df["timestamp"], (df["value"], df["label"])
            )
            value = value.astype(float)
            missing2 = np.isnan(value)
            missing = np.logical_or(missing, missing2).astype(int)
            label = label.astype(float)
            label[np.where(missing == 1)[0]] = np.nan
            value[np.where(missing == 1)[0]] = np.nan
            df2 = pd.DataFrame()
            df2["timestamp"] = timestamp
            df2["value"] = value
            df2["label"] = label
            df2["missing"] = missing.astype(int)
            df2 = df2.bfill()
            df2 = df2.fillna(0)
            df2["label"] = df2["label"].astype(int)
            if data_pre_mode == 0:
                df2["value"], *_ = datapreprocess.standardize_kpi(df2["value"])
            else:
                v = np.asarray(df2["value"])
                v = 2 * (v - train_min) / (train_max - train_min) - 1
                df2["value"] = v
            timestamp, values, labels = (
                np.asarray(df2["timestamp"]),
                np.clip(np.asarray(df2["value"]), -40, 40),
                np.asarray(df2["label"]),
            )
            values[np.where(missing == 1)[0]] = 0
            if (mode == "train" or mode == "valid") and use_label == 1:
                values[np.where(labels == 1)[0]] = 0
            elif (mode == "train" or mode == "valid") and use_label == 0:
                labels[:] = 0
            else:
                pass
            # 平滑处理 加权平均 突出数据的趋势特征
            values = np.convolve(
                values,
                np.ones((sliding_window_size,)) / sliding_window_size,
                mode="valid",
            )
            timestamp = timestamp[sliding_window_size - 1 :]
            labels = labels[sliding_window_size - 1 :]
            missing = missing[sliding_window_size - 1 :]
            value_all.append(values)
            label_all.append(labels)
            missing_all.append(missing)
            # 保存原始时间戳，便于后续编码
            timestamp_all.append(timestamp)
            
            # 预处理时间特征 - 提取分钟、小时和天
            minutes = np.zeros(len(timestamp), dtype=np.float32)
            hours = np.zeros(len(timestamp), dtype=np.float32)
            days = np.zeros(len(timestamp), dtype=np.float32)
            
            for i, ts in enumerate(timestamp):
                dt = datetime.datetime.utcfromtimestamp(int(ts))
                minutes[i] = dt.minute / 60.0  # 归一化到0-1范围
                hours[i] = dt.hour / 24.0      # 归一化到0-1范围
                days[i] = dt.day / 31.0        # 归一化到0-1范围(近似)
            
            # 组合时间特征 [T, 3]
            time_features = np.stack([minutes, hours, days], axis=1)
            time_features_all.append(time_features)
            
            self.sample_num += max(len(values) - window + 1, 0)
        self.samples, self.labels, self.miss_label, self.timestamps, self.time_features = self.__getsamples(
            value_all, label_all, missing_all, timestamp_all, time_features_all
        )
    
    def __getsamples(self, values, labels, missing, timestamps, time_features):
        X = torch.zeros((self.sample_num, 1, self.window))
        Y = torch.zeros((self.sample_num, self.window))
        Z = torch.zeros((self.sample_num, self.window))
        
        T = torch.zeros((self.sample_num, self.window))  # 原始时间戳
        TF = torch.zeros((self.sample_num, 3, self.window))  # 预处理的时间特征 [B, 3, T]
        
        i = 0
        for cnt in range(len(values)):
            v = values[cnt]
            l = labels[cnt]
            m = missing[cnt]
            t = timestamps[cnt]  # 使用真实时间戳
            tf = time_features[cnt]  # 预处理的时间特征 [T, 2]
            
            for j in range(len(v) - self.window + 1):
                X[i, 0, :] = torch.from_numpy(v[j : j + self.window])
                Y[i, :] = torch.from_numpy(np.asarray(l[j : j + self.window]))
                Z[i, :] = torch.from_numpy(np.asarray(m[j : j + self.window]))
                T[i, :] = torch.from_numpy(np.asarray(t[j : j + self.window]))
                
                # 处理时间特征 [T, 3] -> [3, T]
                window_tf = tf[j : j + self.window]  # [window, 3]
                TF[i, :, :] = torch.from_numpy(window_tf.T)  # 转置为 [3, window]
                
                i += 1
        return (X, Y, Z, T, TF)

    def __len__(self):
        return self.sample_num

    def __getitem__(self, idx):
        sample = [self.samples[idx, :, :], self.labels[idx, :], self.miss_label[idx, :], self.timestamps[idx, :], self.time_features[idx, :, :]]
        return sample