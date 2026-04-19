"""
advanced_augmentation.py
遥感图像增强模块
"""
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
import random

class RemoteSensingAugmentation:
    def __init__(self, augmentation_strength=0.7):
        self.strength = augmentation_strength
    
    def __call__(self, x):
        """
        应用数据增强
        x: (C, H, W) 格式的张量
        """
        x_np = x.cpu().numpy()
        C, H, W = x_np.shape
        
        # 水平翻转
        if random.random() < 0.5 * self.strength:
            x_np = np.flip(x_np, axis=2)
        
        # 垂直翻转
        if random.random() < 0.5 * self.strength:
            x_np = np.flip(x_np, axis=1)
        
        # 旋转
        if random.random() < 0.3 * self.strength:
            angle = random.uniform(-30, 30)
            center = (W // 2, H // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            x_np = np.array([cv2.warpAffine(channel, matrix, (W, H)) for channel in x_np])
        
        # 缩放
        if random.random() < 0.3 * self.strength:
            scale = random.uniform(0.8, 1.2)
            new_size = (int(W * scale), int(H * scale))
            x_np = np.array([cv2.resize(channel, new_size) for channel in x_np])
            # 中心裁剪回原尺寸
            if scale > 1:
                start_x = (x_np.shape[2] - W) // 2
                start_y = (x_np.shape[1] - H) // 2
                x_np = x_np[:, start_y:start_y+H, start_x:start_x+W]
            else:
                pad_x = (W - x_np.shape[2]) // 2
                pad_y = (H - x_np.shape[1]) // 2
                x_np = np.pad(x_np, ((0,0), (pad_y, pad_y), (pad_x, pad_x)), mode='constant')
        
        # 亮度调整
        if random.random() < 0.4 * self.strength:
            brightness_factor = random.uniform(0.8, 1.2)
            x_np = x_np * brightness_factor
            x_np = np.clip(x_np, 0, 1)
        
        # 对比度调整
        if random.random() < 0.4 * self.strength:
            contrast_factor = random.uniform(0.8, 1.2)
            mean = np.mean(x_np)
            x_np = (x_np - mean) * contrast_factor + mean
            x_np = np.clip(x_np, 0, 1)
        
        return torch.tensor(x_np, dtype=torch.float32)

# MixUp 实现
def mixup_data(x, y, alpha=1.0):
    """
    MixUp 数据增强
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# CutMix 实现
def cutmix_data(x, y, alpha=1.0):
    """
    CutMix 数据增强
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size)
    
    H, W = x.size()[2], x.size()[3]
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    w = W * np.sqrt(1 - lam)
    h = H * np.sqrt(1 - lam)
    x1 = int(max(0, cx - w//2))
    y1 = int(max(0, cy - h//2))
    x2 = int(min(W, cx + w//2))
    y2 = int(min(H, cy + h//2))
    
    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (H * W))
    
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam

def create_augmented_dataset(dataset, augmentation_factor):
    """创建增强数据集"""
    class AugmentedDataset(Dataset):
        def __init__(self, original_dataset, factor):
            self.original_dataset = original_dataset
            self.factor = factor
        
        def __len__(self):
            return len(self.original_dataset) * self.factor
        
        def __getitem__(self, idx):
            return self.original_dataset[idx % len(self.original_dataset)]
    
    return AugmentedDataset(dataset, augmentation_factor)
