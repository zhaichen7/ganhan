"""
metrics.py - 完整的评价指标计算工具

包含以下指标：
- Accuracy
- Precision (macro)
- Recall (macro)
- F1 (macro)
- AUC (ROC曲线下面积)
- PR-AUC (PR曲线下面积)
- Balanced Accuracy
- MCC (Matthews Correlation Coefficient)
- class 1 Recall (干旱类召回率)
- class 1 F1 (干旱类F1分数)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)


def calculate_all_metrics(y_true, y_pred, y_proba=None):
    """
    计算完整的评价指标
    
    Args:
        y_true (np.ndarray): 真实标签 (0/1)
        y_pred (np.ndarray): 预测标签 (0/1)
        y_proba (np.ndarray): 预测概率 (正类概率)，用于计算AUC和PR-AUC
    
    Returns:
        dict: 包含所有指标的字典
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    metrics = {}
    
    # 基础指标
    metrics['accuracy'] = accuracy_score(y_true, y_pred)
    metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
    metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
    
    # class 1 指标（干旱类）
    metrics['recall_class1'] = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    metrics['f1_class1'] = f1_score(y_true, y_pred, pos_label=1)
    metrics['precision_class1'] = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    
    # class 0 指标（正常类）
    metrics['recall_class0'] = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    metrics['f1_class0'] = f1_score(y_true, y_pred, pos_label=0)
    metrics['precision_class0'] = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    
    # 高级指标
    metrics['balanced_accuracy'] = balanced_accuracy_score(y_true, y_pred)
    metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
    
    # AUC指标（需要概率）
    if y_proba is not None:
        y_proba = np.array(y_proba)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]  # 取正类概率
        
        try:
            metrics['auc'] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics['auc'] = np.nan
        
        try:
            metrics['pr_auc'] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics['pr_auc'] = np.nan
    else:
        metrics['auc'] = np.nan
        metrics['pr_auc'] = np.nan
    
    # 混淆矩阵（转换为 Python 原生 int 类型，便于 JSON 序列化）
    cm = confusion_matrix(y_true, y_pred)
    metrics['tn'] = int(cm[0, 0]) if cm.shape[0] >= 2 and cm.shape[1] >= 2 else 0
    metrics['fp'] = int(cm[0, 1]) if cm.shape[0] >= 2 and cm.shape[1] >= 2 else 0
    metrics['fn'] = int(cm[1, 0]) if cm.shape[0] >= 2 and cm.shape[1] >= 2 else 0
    metrics['tp'] = int(cm[1, 1]) if cm.shape[0] >= 2 and cm.shape[1] >= 2 else 0
    
    return metrics


def print_metrics(metrics, title="Evaluation Metrics"):
    """
    格式化打印评价指标
    
    Args:
        metrics (dict): 评价指标字典
        title (str): 标题
    """
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    # 基础指标
    print(f"基础指标:")
    print(f"  Accuracy:           {metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
    print(f"  MCC:                {metrics['mcc']:.4f}")
    print(f"")
    
    # Macro指标
    print(f"Macro 平均指标:")
    print(f"  Precision (macro):  {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro):     {metrics['recall_macro']:.4f}")
    print(f"  F1 (macro):         {metrics['f1_macro']:.4f}")
    print(f"")
    
    # Class 1 指标（干旱类）
    print(f"Class 1 (干旱) 指标:")
    print(f"  Precision:          {metrics['precision_class1']:.4f}")
    print(f"  Recall:             {metrics['recall_class1']:.4f}")
    print(f"  F1:                 {metrics['f1_class1']:.4f}")
    print(f"")
    
    # Class 0 指标（正常类）
    print(f"Class 0 (正常) 指标:")
    print(f"  Precision:          {metrics['precision_class0']:.4f}")
    print(f"  Recall:             {metrics['recall_class0']:.4f}")
    print(f"  F1:                 {metrics['f1_class0']:.4f}")
    print(f"")
    
    # AUC指标
    print(f"AUC 指标:")
    print(f"  AUC-ROC:            {metrics['auc']:.4f}")
    print(f"  AUC-PR:             {metrics['pr_auc']:.4f}")
    print(f"")
    
    # 混淆矩阵
    print(f"混淆矩阵:")
    print(f"  TN: {metrics['tn']}  FP: {metrics['fp']}")
    print(f"  FN: {metrics['fn']}  TP: {metrics['tp']}")
    print(f"")
    
    # 漏检率
    total_positive = metrics['fn'] + metrics['tp']
    miss_rate = metrics['fn'] / total_positive if total_positive > 0 else np.nan
    print(f"漏检率 (干旱样本被误判为正常): {miss_rate:.4f}")
    print(f"{'='*60}")


def get_metrics_string(metrics):
    """
    获取指标的简洁字符串表示
    
    Args:
        metrics (dict): 评价指标字典
    
    Returns:
        str: 指标字符串
    """
    return (
        f"Acc: {metrics['accuracy']:.4f} | "
        f"BAcc: {metrics['balanced_accuracy']:.4f} | "
        f"MCC: {metrics['mcc']:.4f} | "
        f"F1-m: {metrics['f1_macro']:.4f} | "
        f"AUC: {metrics['auc']:.4f} | "
        f"PR-AUC: {metrics['pr_auc']:.4f} | "
        f"Drought-F1: {metrics['f1_class1']:.4f} | "
        f"Drought-Recall: {metrics['recall_class1']:.4f}"
    )
