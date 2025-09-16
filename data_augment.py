import numpy as np
import torch
import pywt

def missing_data_injection(x, y, z, t, rate, tf=None):
    miss_size = int(rate * x.shape[0] * x.shape[1] * x.shape[2])
    row = torch.randint(low=0, high=x.shape[0], size=(miss_size,))
    col = torch.randint(low=0, high=x.shape[2], size=(miss_size,))
    x[row, :, col] = 0
    z[row, col] = 1
    # 时间特征不需要注入缺失值，保持原样
    
    if tf is not None:
        return x, y, z, t, tf
    else:
        return x, y, z, t

def point_ano(x, y, z, t, rate, tf=None):
    aug_size = int(rate * x.shape[0])
    id_x = torch.randint(low=0, high=x.shape[0], size=(aug_size,))
    x_aug = x[id_x].clone()
    y_aug = y[id_x].clone()
    z_aug = z[id_x].clone()
    t_aug = t[id_x].clone()
    # 处理时间特征（如果提供）
    tf_aug = tf[id_x].clone() if tf is not None else None
    
    if x_aug.shape[1] == 1:
        ano_noise1 = torch.randint(low=1, high=20, size=(int(aug_size/2),))
        ano_noise2 = torch.randint(low=-20, high=-1, size=(aug_size - int(aug_size/2),))
        ano_noise = (torch.cat((ano_noise1, ano_noise2), dim=0)/2).to("cuda")
        x_aug[:,0,-1] += ano_noise
        y_aug[:,-1] = torch.logical_or(y_aug[:,-1], torch.ones_like(y_aug[:,-1]))
    
    if tf is not None:
        return x_aug, y_aug, z_aug, t_aug, tf_aug
    else:
        return x_aug, y_aug, z_aug, t_aug

def seg_ano(x, y, z, t, rate, method, tf=None):
    aug_size = int(rate * x.shape[0])
    idx_1 = torch.arange(aug_size)
    idx_2 = torch.arange(aug_size)
    while torch.any(idx_1 == idx_2):
        idx_1 = torch.randint(low=0, high=x.shape[0], size=(aug_size,))
        idx_2 = torch.randint(low=0, high=x.shape[0], size=(aug_size,))
    x_aug = x[idx_1].clone()
    y_aug = y[idx_1].clone()
    z_aug = z[idx_1].clone()
    t_aug = t[idx_1].clone()
    # 处理时间特征（如果提供）
    tf_aug = tf[idx_1].clone() if tf is not None else None
    
    time_start = torch.randint(low=7, high=x.shape[2], size=(aug_size,))  # seg start
    for i in range(len(idx_2)):
        if method == "swap":
            x_aug[i,:,time_start[i]:] = x[idx_2[i],:,time_start[i]:]
            y_aug[:,time_start[i]:] = torch.logical_or(y_aug[:,time_start[i]:], torch.ones_like(y_aug[:,time_start[i]:]))
            t_aug[i,time_start[i]:] = t[idx_2[i],time_start[i]:]  # 同时交换时间戳
            # 如果提供了时间特征，也交换对应部分
            if tf is not None:
                tf_aug[i,:,time_start[i]:] = tf[idx_2[i],:,time_start[i]:]
    
    if tf is not None:
        return x_aug, y_aug, z_aug, t_aug, tf_aug
    else:
        return x_aug, y_aug, z_aug, t_aug