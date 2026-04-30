# ols_pinn_pure_data_comparison.py
# 基准方法对比：标准PINN / OLS-PINN（纯数据驱动，无物理约束）
# 普通全连接网络，不施加任何频率域约束或正弦基结构

import warnings
warnings.filterwarnings("ignore")
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
tf = tf.compat.v1
tf.disable_eager_execution()

import numpy as np
import matplotlib.pyplot as plt
import pathlib
import math
import json
import threading
import time

from scipy.special import erfinv
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

from microseismic_gen_data import load_microseismic_file
from data_augmentation import inject_anomalies
from evaluation import compute_detection_metrics, compute_reconstruction_metrics

# 配置参数
FILE = "../data/signal/1.txt"
SAVE = "../results_baseline/Standard_PINN"
WINDOW = 64
OVERLAP = 0.5
MAX_WINDOWS = 5

CONFIG = {
    "anomaly_ratio": 0.05,
    "layers": [1, 128, 128, 1],
    "adam_iter": 5000,
    "lr": 1e-3,
    "use_lbfgs": True,
    "lbfgs_maxiter": 300,
    "lbfgs_timeout": 600,
    "mad_k": 2.0,
    "seed": 42
}


def compute_relative_error_normal(original, reconstructed):
    original = original.ravel()
    reconstructed = reconstructed.ravel()
    lr = LinearRegression()
    lr.fit(reconstructed.reshape(-1, 1), original)
    recon_scaled = lr.predict(reconstructed.reshape(-1, 1)).ravel()
    return np.linalg.norm(original - recon_scaled) / (np.linalg.norm(original) + 1e-8) * 100


class StandardPINN:
    """标准PINN（OLS-PINN）：普通全连接网络，无物理约束"""
    def __init__(self, X, u, layers, lb, ub, loss_type='l2'):
        self.X = X; self.u = u; self.lb = lb; self.ub = ub
        self.layers = layers; self.loss_type = loss_type
        self.weights, self.biases = self.init_nn(layers)

        self.x_tf = tf.placeholder(tf.float32, shape=[None, 1])
        self.u_tf = tf.placeholder(tf.float32, shape=[None, 1])
        self.lr_tf = tf.placeholder(tf.float32, shape=[])
        self.pred = self.neural_net(self.x_tf)
        if loss_type == 'l1':
            self.loss = tf.reduce_mean(tf.abs(self.pred - self.u_tf))
        else:
            self.loss = tf.reduce_mean(tf.square(self.pred - self.u_tf))
        self.err = tf.abs(self.pred - self.u_tf)
        vars_all = self.weights + self.biases
        self.train_op = tf.train.AdamOptimizer(self.lr_tf).minimize(self.loss, var_list=vars_all)
        self.sess = tf.Session()
        self.sess.run(tf.global_variables_initializer())

    def init_nn(self, layers):
        weights = []; biases = []
        for l in range(len(layers) - 1):
            W = tf.Variable(tf.truncated_normal([layers[l], layers[l+1]],
                stddev=np.sqrt(2/(layers[l]+layers[l+1]))), dtype=tf.float32)
            b = tf.Variable(tf.zeros([1, layers[l+1]], dtype=tf.float32), dtype=tf.float32)
            weights.append(W); biases.append(b)
        return weights, biases

    def neural_net(self, X):
        H = 2.0 * (X - self.lb) / (self.ub - self.lb) - 1.0
        for l in range(len(self.weights) - 1):
            H = tf.tanh(tf.add(tf.matmul(H, self.weights[l]), self.biases[l]))
        Y = tf.add(tf.matmul(H, self.weights[-1]), self.biases[-1])
        return Y

    def train_adam(self, iters, lr):
        tf_dict = {self.x_tf: self.X, self.u_tf: self.u, self.lr_tf: lr}
        for it in range(iters):
            self.sess.run(self.train_op, tf_dict)

    def train_lbfgs_with_timeout(self, maxiter=100, timeout_seconds=600):
        vars_all = self.weights + self.biases
        init_params, shapes = [], []
        for v in vars_all:
            val = self.sess.run(v)
            shapes.append(val.shape)
            init_params.append(val.astype(np.float64).flatten())
        init_flat = np.concatenate(init_params)
        best_result = {"x": init_flat, "fun": float('inf')}

        def loss_func(flat_params):
            start = 0; feed_dict = {}
            for i, v in enumerate(vars_all):
                size = np.prod(shapes[i])
                feed_dict[v] = flat_params[start:start+size].reshape(shapes[i]).astype(np.float32)
                start += size
            feed_dict[self.x_tf] = self.X; feed_dict[self.u_tf] = self.u
            loss_val = self.sess.run(self.loss, feed_dict).astype(np.float64)
            if loss_val < best_result["fun"]:
                best_result["fun"] = loss_val
                best_result["x"] = flat_params.copy()
            return loss_val

        def grad_func(flat_params):
            start = 0; feed_dict = {}
            for i, v in enumerate(vars_all):
                size = np.prod(shapes[i])
                feed_dict[v] = flat_params[start:start+size].reshape(shapes[i]).astype(np.float32)
                start += size
            feed_dict[self.x_tf] = self.X; feed_dict[self.u_tf] = self.u
            grads = tf.gradients(self.loss, vars_all)
            grad_vals = self.sess.run(grads, feed_dict)
            return np.concatenate([g.astype(np.float64).flatten() for g in grad_vals])

        print(f"    L-BFGS: maxiter={maxiter}, timeout={timeout_seconds}s, initial loss={loss_func(init_flat):.4e}")
        result_container = [None]; exception_container = [None]
        start_time = time.time()

        def optimize():
            try:
                result_container[0] = minimize(loss_func, init_flat, method='L-BFGS-B',
                    jac=grad_func, options={'maxiter': maxiter, 'disp': False})
            except Exception as e:
                exception_container[0] = e

        thread = threading.Thread(target=optimize)
        thread.start(); thread.join(timeout=timeout_seconds)
        elapsed = time.time() - start_time

        if thread.is_alive():
            print(f"    L-BFGS timeout after {elapsed:.1f}s, using best result (loss={best_result['fun']:.4e})")
            final_x = best_result["x"]
        elif exception_container[0] is not None:
            print(f"    L-BFGS error, using best result (loss={best_result['fun']:.4e})")
            final_x = best_result["x"]
        else:
            final_x = result_container[0].x
            print(f"    L-BFGS complete: final loss={result_container[0].fun:.4e}, time={elapsed:.1f}s")

        start = 0
        for i, v in enumerate(vars_all):
            size = np.prod(shapes[i])
            self.sess.run(v.assign(final_x[start:start+size].reshape(shapes[i]).astype(np.float32)))
            start += size

    def train(self, adam_iters, lr, use_lbfgs=True, lbfgs_maxiter=100, lbfgs_timeout=600):
        print(f"    Training: {self.loss_type.upper()} loss (Standard PINN)")
        self.train_adam(adam_iters, lr)
        if use_lbfgs:
            self.train_lbfgs_with_timeout(maxiter=lbfgs_maxiter, timeout_seconds=lbfgs_timeout)

    def sieve(self, k=2.0):
        err = self.sess.run(self.err, {self.x_tf: self.X, self.u_tf: self.u}).ravel()
        sigma = np.median(np.abs(err)) / (math.sqrt(2) * erfinv(0.5))
        return err <= k * sigma

    def predict(self, x):
        return self.sess.run(self.pred, {self.x_tf: x})


def split_into_windows(data, size=64, overlap=0.5):
    stride = int(size * (1 - overlap))
    windows = []
    for s in range(0, len(data) - size + 1, stride):
        windows.append({"start": s, "end": s + size, "data": data[s:s + size]})
    return windows


def align_overlap(prev_pred, curr_pred, overlap=32, prev_shift=0, momentum=0.7, max_shift=8):
    a = prev_pred.ravel(); b = curr_pred.ravel()
    best_shift, best_score = 0, -1e9
    for shift in range(-max_shift, max_shift + 1):
        bb = np.roll(b, shift)
        corr = np.corrcoef(a[-overlap:], bb[:overlap])[0, 1]
        score = corr - 0.05 * abs(shift - prev_shift)
        if score > best_score:
            best_score, best_shift = score, shift
    smoothed = momentum * prev_shift + (1 - momentum) * best_shift
    return np.roll(b, int(round(smoothed))).reshape(-1, 1), smoothed


def process_window(data, idx, global_mean, global_std):
    N = len(data)
    t = np.linspace(0, 1, N).reshape(-1, 1)
    u_clean = data.reshape(-1, 1)

    u_corrupt, labels, _ = inject_anomalies(u_clean.ravel(), anomaly_ratio=CONFIG["anomaly_ratio"],
                                            seed=CONFIG["seed"] + idx)
    u_corrupt = u_corrupt.reshape(-1, 1)
    u_norm = (u_corrupt - global_mean) / (global_std + 1e-8)

    lb, ub = np.array([0.0]), np.array([1.0])

    # 标准PINN：无物理约束，普通全连接网络
    tf.reset_default_graph()
    model = StandardPINN(t, u_norm, CONFIG["layers"], lb, ub, loss_type='l2')
    model.train(CONFIG["adam_iter"], CONFIG["lr"], CONFIG["use_lbfgs"],
                CONFIG["lbfgs_maxiter"], CONFIG["lbfgs_timeout"])

    pred_norm = model.predict(t)
    pred = pred_norm * global_std + global_mean

    lr = LinearRegression()
    lr.fit(pred.reshape(-1, 1), u_clean.ravel())
    pred_aligned = lr.predict(pred.reshape(-1, 1)).reshape(-1, 1)

    recon_metrics = compute_reconstruction_metrics(u_clean, pred_aligned)
    recon_metrics["relative_error_percent"] = compute_relative_error_normal(u_clean, pred_aligned)

    residual = np.abs(u_corrupt - pred_aligned).ravel()
    sigma = np.median(residual) / 0.6745
    th = CONFIG["mad_k"] * sigma
    pred_binary = (residual > th).astype(int)
    det_metrics = compute_detection_metrics(labels.ravel(), pred_binary)

    return {
        "pred": pred_aligned,
        "corr": recon_metrics["correlation"],
        "rel_error": recon_metrics["relative_error_percent"],
        "consistency": recon_metrics["consistency"],
        "accuracy": det_metrics["accuracy"], "precision": det_metrics["precision"],
        "recall": det_metrics["recall"], "f1": det_metrics["f1_score"],
        "tp": det_metrics["tp"], "fp": det_metrics["fp"],
        "fn": det_metrics["fn"], "tn": det_metrics["tn"]
    }


if __name__ == "__main__":
    path = pathlib.Path(SAVE)
    path.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BASELINE: Standard PINN / OLS-PINN (Pure Data-Driven, No Physics)")
    print("=" * 70)

    _, u_full = load_microseismic_file(FILE)
    u_full = u_full.ravel()
    print(f"Total length: {len(u_full)} points")

    global_mean = np.mean(u_full); global_std = np.std(u_full)

    windows = split_into_windows(u_full, WINDOW, OVERLAP)[:MAX_WINDOWS]
    print(f"Total windows: {len(windows)}")

    all_results = []
    prev_pred = None; prev_shift = 0

    for i, w in enumerate(windows):
        print(f"\n--- Window {i+1}/{len(windows)} ---")
        res = process_window(w["data"], i, global_mean, global_std)
        res["start"] = w["start"]; res["end"] = w["end"]

        if prev_pred is not None:
            aligned, prev_shift = align_overlap(prev_pred, res["pred"],
                overlap=int(WINDOW * OVERLAP), prev_shift=prev_shift)
            res["pred"] = aligned

        prev_pred = res["pred"]; all_results.append(res)
        print(f"  Corr={res['corr']:.4f}, F1={res['f1']*100:.2f}%")

    # 拼接
    stitched = np.zeros(len(u_full)); weights = np.zeros(len(u_full))
    win = np.hanning(WINDOW)
    for r in all_results:
        s, e = r["start"], r["end"]
        stitched[s:e] += r["pred"].ravel() * win
        weights[s:e] += win
    stitched /= (weights + 1e-8)
    valid_len = windows[-1]["end"]

    lr_global = LinearRegression()
    lr_global.fit(stitched[:valid_len].reshape(-1,1), u_full[:valid_len].reshape(-1,1))
    stitched_aligned = lr_global.predict(stitched[:valid_len].reshape(-1,1)).ravel()

    u_orig = u_full[:valid_len] - np.mean(u_full[:valid_len])
    u_pred_full = stitched_aligned - np.mean(stitched_aligned)
    full_corr = np.corrcoef(u_orig, u_pred_full)[0, 1]
    full_rel_error = np.linalg.norm(u_orig - u_pred_full) / (np.linalg.norm(u_orig) + 1e-8) * 100

    avg_accuracy = np.mean([r["accuracy"] for r in all_results])
    avg_precision = np.mean([r["precision"] for r in all_results])
    avg_recall = np.mean([r["recall"] for r in all_results])
    avg_f1 = np.mean([r["f1"] for r in all_results])
    total_tp = sum([r["tp"] for r in all_results])
    total_fp = sum([r["fp"] for r in all_results])
    total_fn = sum([r["fn"] for r in all_results])
    total_tn = sum([r["tn"] for r in all_results])

    print("\nBASELINE RESULTS (Standard PINN / OLS-PINN - Pure Data-Driven)")
    print(f"Accuracy:     {avg_accuracy*100:.2f}%")
    print(f"Precision:    {avg_precision*100:.2f}%")
    print(f"Recall:       {avg_recall*100:.2f}%")
    print(f"F1-Score:     {avg_f1*100:.2f}%")
    print(f"Consistency:  {full_corr*100:.2f}%")
    print(f"Rel Error:    {full_rel_error:.2f}%")
    print(f"TP: {total_tp}, FP: {total_fp}, FN: {total_fn}, TN: {total_tn}")

    # 保存JSON结果
    results = {
        "method": "Standard_PINN",
        "accuracy": float(avg_accuracy), "precision": float(avg_precision),
        "recall": float(avg_recall), "f1_score": float(avg_f1),
        "consistency": float(full_corr), "relative_error": float(full_rel_error),
        "tp": int(total_tp), "fp": int(total_fp), "fn": int(total_fn), "tn": int(total_tn)
    }
    with open(str(path / "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ========== 可视化 ==========
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 全波形对比
    axes[0, 0].plot(u_orig, color="gray", alpha=0.7, label="Original")
    axes[0, 0].plot(u_pred_full, color="red", linewidth=2, label="Standard PINN")
    axes[0, 0].set_xlabel("Time Points")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].set_title(f"Standard PINN - Corr: {full_corr:.4f}")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # 各窗口相关性
    corrs = [r["corr"] for r in all_results]
    avg_corr = np.mean(corrs)
    axes[0, 1].bar(range(1, len(corrs) + 1), corrs, color="steelblue")
    axes[0, 1].axhline(y=avg_corr, color="r", linestyle="--", label=f"Mean: {avg_corr:.4f}")
    axes[0, 1].set_xlabel("Window Index")
    axes[0, 1].set_ylabel("Correlation")
    axes[0, 1].set_title("Correlation per Window")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 各窗口F1-Score
    f1s = [r["f1"] * 100 for r in all_results]
    axes[1, 0].bar(range(1, len(f1s) + 1), f1s, color="coral")
    axes[1, 0].axhline(y=avg_f1 * 100, color="r", linestyle="--", label=f"Mean: {avg_f1*100:.1f}%")
    axes[1, 0].set_xlabel("Window Index")
    axes[1, 0].set_ylabel("F1-Score (%)")
    axes[1, 0].set_title("F1-Score per Window")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # 性能汇总表
    axes[1, 1].axis("off")
    table_data = [
        ["Metric", "Value"],
        ["Accuracy", f"{avg_accuracy*100:.2f}%"],
        ["Precision", f"{avg_precision*100:.2f}%"],
        ["Recall", f"{avg_recall*100:.2f}%"],
        ["F1-Score", f"{avg_f1*100:.2f}%"],
        ["Consistency", f"{full_corr*100:.2f}%"],
        ["Rel Error", f"{full_rel_error:.2f}%"],
    ]
    table = axes[1, 1].table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.5, 2.0)
    axes[1, 1].set_title("Standard PINN Summary", pad=20)

    plt.tight_layout()
    plt.savefig(str(path / "results.png"), dpi=150)
    plt.close()

    print(f"Results plot saved to {path / 'results.png'}")
    print(f"\nSaved: {path}")