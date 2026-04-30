# ===============================================================
# evaluation.py（完整版）
# ===============================================================
"""
性能评估模块
计算异常检测和重构质量的所有指标
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.linear_model import LinearRegression


def compute_detection_metrics(true_labels, predicted_labels):
    """计算异常检测指标"""
    acc = accuracy_score(true_labels, predicted_labels)
    prec = precision_score(true_labels, predicted_labels, zero_division=0)
    rec = recall_score(true_labels, predicted_labels, zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, zero_division=0)

    cm = confusion_matrix(true_labels, predicted_labels)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0

    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn)
    }


def compute_reconstruction_metrics(original, reconstructed):
    """
    计算重构质量指标
    """
    original = original.ravel()
    reconstructed = reconstructed.ravel()

    rel_error = np.linalg.norm(original - reconstructed, 2) / (np.linalg.norm(original, 2) + 1e-8)
    rel_error_percent = rel_error * 100

    correlation = np.corrcoef(original, reconstructed)[0, 1]
    if np.isnan(correlation):
        correlation = 0.0
    consistency = max(0, correlation) * 100

    mae = np.mean(np.abs(original - reconstructed))
    mse = np.mean((original - reconstructed) ** 2)

    return {
        'relative_error': float(rel_error),
        'relative_error_percent': float(rel_error_percent),
        'consistency': float(consistency),
        'correlation': float(correlation),
        'mae': float(mae),
        'mse': float(mse)
    }


def compute_relative_error_aligned(original, reconstructed):
    """
    计算去直流+幅值对齐后的相对误差（更准确的形状误差）
    """
    original = original.ravel()
    reconstructed = reconstructed.ravel()

    # 去直流
    orig = original - np.mean(original)
    recon = reconstructed - np.mean(reconstructed)

    # 幅值对齐（无偏置）
    lr = LinearRegression(fit_intercept=False)
    lr.fit(recon.reshape(-1, 1), orig)
    recon_scaled = lr.predict(recon.reshape(-1, 1)).ravel()

    rel_error = np.linalg.norm(orig - recon_scaled) / (np.linalg.norm(orig) + 1e-8) * 100

    return rel_error


def print_all_metrics(detection_metrics, reconstruction_metrics, target_check=True):
    """
    打印所有评估指标
    """
    print("\n" + "=" * 70)
    print("PERFORMANCE EVALUATION - ALL METRICS")
    print("=" * 70)

    print("\n" + "-" * 50)
    print("ANOMALY DETECTION METRICS")
    print("-" * 50)

    acc = detection_metrics['accuracy'] * 100
    prec = detection_metrics['precision'] * 100
    rec = detection_metrics['recall'] * 100
    f1 = detection_metrics['f1_score'] * 100

    print(f"  Accuracy:   {acc:.2f}%", end="")
    if target_check:
        print(f"  {'✅' if acc >= 95.0 else '❌'} (target: ≥95%)")
    else:
        print()

    print(f"  Precision:  {prec:.2f}%", end="")
    if target_check:
        print(f"  {'✅' if prec >= 92.0 else '❌'} (target: ≥92%)")
    else:
        print()

    print(f"  Recall:     {rec:.2f}%", end="")
    if target_check:
        print(f"  {'✅' if rec >= 90.0 else '❌'} (target: ≥90%)")
    else:
        print()

    print(f"  F1-Score:   {f1:.2f}%", end="")
    if target_check:
        print(f"  {'✅' if f1 >= 91.0 else '❌'} (target: ≥91%)")
    else:
        print()

    print(f"\n  Confusion Matrix:")
    print(f"    TP: {detection_metrics['tp']:4d}  FP: {detection_metrics['fp']:4d}")
    print(f"    FN: {detection_metrics['fn']:4d}  TN: {detection_metrics['tn']:4d}")

    print("\n" + "-" * 50)
    print("RECONSTRUCTION QUALITY METRICS")
    print("-" * 50)

    rel_err = reconstruction_metrics['relative_error_percent']
    cons = reconstruction_metrics['consistency']

    print(f"  Relative Error: {rel_err:.3f}%", end="")
    if target_check:
        print(f"  {'✅' if rel_err <= 1.0 else '❌'} (target: ≈1%)")
    else:
        print()

    print(f"  Consistency:    {cons:.2f}%", end="")
    if target_check:
        print(f"  {'✅' if cons >= 95.0 else '❌'} (target: ≥95%)")
    else:
        print()

    print(f"\n  Additional Metrics:")
    print(f"    Correlation: {reconstruction_metrics['correlation']:.4f}")
    print(f"    MAE:         {reconstruction_metrics['mae']:.4f}")
    print(f"    MSE:         {reconstruction_metrics['mse']:.4f}")

    print("=" * 70)