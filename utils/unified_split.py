#!/usr/bin/env python3
"""
统一数据划分工具

确保所有实验使用完全相同的数据划分，避免训练/验证/测试集之间的样本重叠。
实现标准的K-fold交叉验证：每个样本恰好进入一次测试集。
"""
import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

def generate_unified_split(csv_path, num_folds=5, val_size_ratio=1/9, 
                          random_state=42, save_dir=None):
    """
    生成标准的K-fold交叉验证数据划分。
    
    标准5-fold交叉验证特性：
    - 每个样本恰好进入一次测试集
    - 训练集和验证集从剩余数据中划分
    - 保持类别分层
    
    Args:
        csv_path: 标签CSV文件路径
        num_folds: 交叉验证的fold数
        val_size_ratio: 验证集占训练+验证集的比例 (默认1/9，即总数据的10%)
        random_state: 基础随机种子
        save_dir: 保存划分文件的目录
    
    Returns:
        splits: 包含所有fold划分的字典
    """
    df = pd.read_csv(csv_path)
    all_ids = np.array(df['id'].tolist())
    all_labels = np.array(df['label'].tolist())
    
    # 使用StratifiedKFold实现标准K-fold交叉验证
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=random_state)
    
    splits = {}
    fold_idx = 1
    
    for train_val_indices, test_indices in skf.split(all_ids, all_labels):
        # 测试集：每个fold的测试集是不重叠的
        test_ids = all_ids[test_indices].tolist()
        train_val_ids = all_ids[train_val_indices].tolist()
        train_val_labels = all_labels[train_val_indices].tolist()
        
        # 从 train_val 中划分 train 和 val（分层）
        train_ids, val_ids = train_test_split(
            train_val_ids,
            test_size=val_size_ratio,
            random_state=random_state,
            stratify=train_val_labels
        )
        
        splits[f'fold_{fold_idx}'] = {
            'train_ids': train_ids,
            'val_ids': val_ids,
            'test_ids': test_ids,
            'seed': random_state
        }
        
        print(f"Fold {fold_idx}: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
        fold_idx += 1
    
    # 验证：确保所有样本恰好进入一次测试集
    all_test_ids = []
    for fold_name, split in splits.items():
        all_test_ids.extend(split['test_ids'])
    
    # 检查是否有重复
    if len(all_test_ids) != len(set(all_test_ids)):
        print("\n警告：测试集存在重叠！")
    else:
        print(f"\n验证通过：所有 {len(all_test_ids)} 个样本恰好进入一次测试集")
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, 'unified_split.json')
        with open(save_path, 'w') as f:
            json.dump(splits, f, indent=4)
        print(f"划分已保存到: {save_path}")
    
    return splits

def load_unified_split(split_path):
    """
    加载已保存的统一划分
    
    Args:
        split_path: 划分文件路径
    
    Returns:
        splits: 包含所有fold划分的字典
    """
    with open(split_path, 'r') as f:
        splits = json.load(f)
    return splits

def check_no_overlap(splits):
    """
    检查划分是否有重叠
    
    Args:
        splits: 包含所有fold划分的字典
    
    Returns:
        bool: 是否无重叠
    """
    for fold_name, split in splits.items():
        train_set = set(split['train_ids'])
        val_set = set(split['val_ids'])
        test_set = set(split['test_ids'])
        
        overlap_train_val = train_set & val_set
        overlap_train_test = train_set & test_set
        overlap_val_test = val_set & test_set
        
        if overlap_train_val:
            print(f"警告: {fold_name} 的训练集和验证集有 {len(overlap_train_val)} 个重叠样本")
            return False
        if overlap_train_test:
            print(f"警告: {fold_name} 的训练集和测试集有 {len(overlap_train_test)} 个重叠样本")
            return False
        if overlap_val_test:
            print(f"警告: {fold_name} 的验证集和测试集有 {len(overlap_val_test)} 个重叠样本")
            return False
    
    print("✓ 所有划分无重叠")
    return True

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='生成统一数据划分')
    parser.add_argument('--csv_path', type=str, required=True, help='标签CSV文件路径')
    parser.add_argument('--num_folds', type=int, default=5, help='交叉验证fold数')
    parser.add_argument('--test_size', type=float, default=0.1, help='测试集比例')
    parser.add_argument('--val_size_ratio', type=float, default=1/9, help='验证集占train_val的比例')
    parser.add_argument('--random_state', type=int, default=42, help='基础随机种子')
    parser.add_argument('--save_dir', type=str, default='/home/zyb/zcl/addfuse1/splits', help='保存目录')
    args = parser.parse_args()
    
    splits = generate_unified_split(
        csv_path=args.csv_path,
        num_folds=args.num_folds,
        test_size=args.test_size,
        val_size_ratio=args.val_size_ratio,
        random_state=args.random_state,
        save_dir=args.save_dir
    )
    
    check_no_overlap(splits)