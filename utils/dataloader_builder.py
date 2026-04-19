#!/usr/bin/env python3
"""
支持统一划分的数据加载器构建工具
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch.utils.data import DataLoader
from datasets.dataset_drought import DroughtDataset
from utils.advanced_augmentation import create_augmented_dataset

def build_dataloaders_from_ids(
    csv_path,
    data_root,
    train_ids,
    val_ids,
    test_ids,
    batch_size=4,
    num_workers=4,
    augment_train=True,
    normalize_method='percentile',
    target_size=(224, 224),
    augmentation_factor=5,
    modalities=['rgb', 'tir', 'ms']
):
    """
    使用预定义的 ids 列表构建数据加载器
    
    Args:
        csv_path: 标签CSV文件路径
        data_root: 数据根目录
        train_ids: 训练集样本ID列表
        val_ids: 验证集样本ID列表
        test_ids: 测试集样本ID列表
        batch_size: 批大小
        num_workers: 数据加载线程数
        augment_train: 是否对训练集进行数据增强
        normalize_method: 归一化方法
        target_size: 目标图像尺寸
        augmentation_factor: 数据增强倍数
        modalities: 使用的模态列表
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # 创建训练集
    train_ds = DroughtDataset(
        csv_path, data_root, train_ids,
        augment=augment_train,
        normalize_method=normalize_method,
        target_size=target_size,
        modalities=modalities,
    )
    
    # 如果启用增强，扩展训练集
    if augment_train and augmentation_factor > 0:
        train_ds = create_augmented_dataset(train_ds, augmentation_factor)
        print(f'Data augmentation enabled: training samples extended from {len(train_ds.original_dataset)} to {len(train_ds)}')
    
    # 创建验证集
    val_ds = DroughtDataset(
        csv_path, data_root, val_ids,
        augment=False,
        normalize_method=normalize_method,
        target_size=target_size,
        modalities=modalities,
    )
    
    # 创建测试集
    test_ds = DroughtDataset(
        csv_path, data_root, test_ids,
        augment=False,
        normalize_method=normalize_method,
        target_size=target_size,
        modalities=modalities,
    )
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    print(f"数据集划分:")
    print(f"  训练集: {len(train_ids)} samples")
    print(f"  验证集: {len(val_ids)} samples")
    print(f"  测试集: {len(test_ids)} samples")
    
    return train_loader, val_loader, test_loader