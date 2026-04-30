# ablation_with_pde.py
# 消融实验E3：窗口化 + 自适应频率 + PDE约束（带超时）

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
from data_augmentation import extract_spectral_features, inject_anomalies
from evaluation import compute_detection_metrics, compute_reconstruction_metrics

# 配置参数
FILE = "../data/signal/1.txt"
SAVE = "../results_ablation/E3_with_pde"
WINDOW = 64
OVERLAP = 0.5
MAX_WINDOWS = 5
K_FREQS = 7

CONFIG = {
    "anomaly_ratio": 0.05,
    "layers": [1, 128, 128, 1],
    "adam1": 5000,
    "adam2": 2000,
    "lr": 1e-3,
    "use_lbfgs": True,
    "lbfgs_maxiter": 300,
    "lbfgs_timeout": 600,
    "mad_k": 2.0,
    "freq_alpha": 0.7,
    "pde_weight": 0.1,
    "seed": 42
}


def compute_relative_error_normal(original, reconstructed):
    original = original.ravel()
    reconstructed = reconstructed.ravel()
    lr = LinearRegression()
    lr.fit(reconstructed.reshape(-1, 1), original)
    recon_scaled = lr.predict(reconstructed.reshape(-1, 1)).ravel()
    return np.linalg.norm(original - recon_scaled) / (np.linalg.norm(original) + 1e-8) * 100


def adapt_frequencies(global_freqs, global_phases, local_data, alpha=0.7):
    local_features, _ = extract_spectral_features(local_data, K=len(global_freqs), zero_padding=4)
    adapted_freqs = []
    adapted_phases = []
    for g_freq, g_phase, l_feat in zip(global_freqs, global_phases, local_features):
        adapted_freq = alpha * g_freq + (1 - alpha) * l_feat["freq"]
        phase_diff = l_feat["phase"] - g_phase
        phase_diff = np.arctan2(np.sin(phase_diff), np.cos(phase_diff))
        adapted_phase = g_phase + (1 - alpha) * phase_diff
        adapted_freqs.append(adapted_freq)
        adapted_phases.append(adapted_phase)
    return adapted_freqs, adapted_phases


# PINN with PDE约束
class AdaptiveFreqPINN_PDE:
    def __init__(self, X, u, freqs, phases, layers, lb, ub, loss_type='l2', pde_weight=0.1):
        self.X = X
        self.u = u
        self.freqs = freqs
        self.phases = phases
        self.K = len(freqs)
        self.lb = lb
        self.ub = ub
        self.layers = layers
        self.loss_type = loss_type
        self.pde_weight = pde_weight
        self.weights = []
        self.biases = []
        for _ in range(self.K):
            w, b = self.init_nn(layers)
            self.weights.append(w)
            self.biases.append(b)

        self.x_tf = tf.placeholder(tf.float32, shape=[None, 1])
        self.u_tf = tf.placeholder(tf.float32, shape=[None, 1])
        self.lr_tf = tf.placeholder(tf.float32, shape=[])
        self.x_f_tf = tf.placeholder(tf.float32, shape=[None, 1])  # PDE配点

        self.pred = self.net_u(self.x_tf)
        self.pred_f = self.net_u(self.x_f_tf)

        if loss_type == 'l1':
            self.data_loss = tf.reduce_mean(tf.abs(self.pred - self.u_tf))
        else:
            self.data_loss = tf.reduce_mean(tf.square(self.pred - self.u_tf))

        self.pde_loss = self.compute_pde_loss(self.x_f_tf)
        self.loss = self.data_loss + self.pde_weight * self.pde_loss
        self.err = tf.abs(self.pred - self.u_tf)

        vars_all = []
        for i in range(self.K):
            vars_all += self.weights[i]
            vars_all += self.biases[i]
        self.train_op = tf.train.AdamOptimizer(self.lr_tf).minimize(self.loss, var_list=vars_all)
        self.sess = tf.Session()
        self.sess.run(tf.global_variables_initializer())

    def init_nn(self, layers):
        W_all, b_all = [], []
        for l in range(len(layers) - 1):
            W = tf.Variable(
                tf.truncated_normal([layers[l], layers[l + 1]], stddev=np.sqrt(2 / (layers[l] + layers[l + 1]))),
                dtype=tf.float32)
            b = tf.Variable(tf.zeros([1, layers[l + 1]], dtype=tf.float32), dtype=tf.float32)
            W_all.append(W)
            b_all.append(b)
        return W_all, b_all

    def sub_net(self, x, W, b):
        H = 2.0 * (x - self.lb) / (self.ub - self.lb) - 1.0
        for l in range(len(W) - 1):
            H = tf.tanh(tf.matmul(H, W[l]) + b[l])
        return tf.matmul(H, W[-1]) + b[-1]

    def net_u(self, x):
        out = 0.0
        for k in range(self.K):
            amp = self.sub_net(x, self.weights[k], self.biases[k])
            base = tf.sin(2 * np.pi * self.freqs[k] * x + self.phases[k])
            out += amp * base
        return out

    def compute_pde_loss(self, x):
        u = self.net_u(x)
        u_x = tf.gradients(u, x)[0]
        u_xx = tf.gradients(u_x, x)[0]
        c = 1.0
        u_tt = - (2 * np.pi * self.freqs[0]) ** 2 * u
        pde_residual = u_tt - c ** 2 * u_xx
        return tf.reduce_mean(tf.square(pde_residual))

    def train_adam(self, iters, lr):
        x_f = np.linspace(self.lb[0], self.ub[0], 100).reshape(-1, 1)
        tf_dict = {self.x_tf: self.X, self.u_tf: self.u,
                   self.x_f_tf: x_f, self.lr_tf: lr}
        for it in range(iters):
            self.sess.run(self.train_op, tf_dict)

    def train_lbfgs_with_timeout(self, maxiter=100, timeout_seconds=600):
        vars_all = []
        for i in range(self.K):
            vars_all += self.weights[i]
            vars_all += self.biases[i]

        init_params, shapes = [], []
        for v in vars_all:
            val = self.sess.run(v)
            shapes.append(val.shape)
            init_params.append(val.astype(np.float64).flatten())
        init_flat = np.concatenate(init_params)

        x_f = np.linspace(self.lb[0], self.ub[0], 100).reshape(-1, 1)
        best_result = {"x": init_flat, "fun": float('inf')}

        def loss_func(flat_params):
            start, idx = 0, 0
            feed_dict = {}
            for i in range(self.K):
                for w in self.weights[i]:
                    size = np.prod(shapes[idx])
                    val = flat_params[start:start + size].reshape(shapes[idx]).astype(np.float32)
                    feed_dict[w] = val
                    start += size
                    idx += 1
                for b in self.biases[i]:
                    size = np.prod(shapes[idx])
                    val = flat_params[start:start + size].reshape(shapes[idx]).astype(np.float32)
                    feed_dict[b] = val
                    start += size
                    idx += 1
            feed_dict[self.x_tf] = self.X
            feed_dict[self.u_tf] = self.u
            feed_dict[self.x_f_tf] = x_f
            loss_val = self.sess.run(self.loss, feed_dict).astype(np.float64)
            if loss_val < best_result["fun"]:
                best_result["fun"] = loss_val
                best_result["x"] = flat_params.copy()
            return loss_val

        def grad_func(flat_params):
            start, idx = 0, 0
            feed_dict = {}
            for i in range(self.K):
                for w in self.weights[i]:
                    size = np.prod(shapes[idx])
                    val = flat_params[start:start + size].reshape(shapes[idx]).astype(np.float32)
                    feed_dict[w] = val
                    start += size
                    idx += 1
                for b in self.biases[i]:
                    size = np.prod(shapes[idx])
                    val = flat_params[start:start + size].reshape(shapes[idx]).astype(np.float32)
                    feed_dict[b] = val
                    start += size
                    idx += 1
            feed_dict[self.x_tf] = self.X
            feed_dict[self.u_tf] = self.u
            feed_dict[self.x_f_tf] = x_f
            grads = tf.gradients(self.loss, vars_all)
            grad_vals = self.sess.run(grads, feed_dict)
            return np.concatenate([g.astype(np.float64).flatten() for g in grad_vals])

        print(f"    L-BFGS: maxiter={maxiter}, timeout={timeout_seconds}s, initial loss={loss_func(init_flat):.4e}")

        result_container = [None]
        exception_container = [None]
        start_time = time.time()

        def optimize():
            try:
                result_container[0] = minimize(
                    loss_func, init_flat,
                    method='L-BFGS-B',
                    jac=grad_func,
                    options={'maxiter': maxiter, 'disp': False}
                )
            except Exception as e:
                exception_container[0] = e

        thread = threading.Thread(target=optimize)
        thread.start()
        thread.join(timeout=timeout_seconds)

        elapsed = time.time() - start_time

        if thread.is_alive():
            print(f"    L-BFGS timeout after {elapsed:.1f}s, using best result (loss={best_result['fun']:.4e})")
            final_x = best_result["x"]
        elif exception_container[0] is not None:
            print(f"    L-BFGS error: {exception_container[0]}, using best result (loss={best_result['fun']:.4e})")
            final_x = best_result["x"]
        else:
            result = result_container[0]
            final_x = result.x
            print(f"    L-BFGS complete: final loss={result.fun:.4e}, time={elapsed:.1f}s")

        start, idx = 0, 0
        for i in range(self.K):
            for w in self.weights[i]:
                size = np.prod(shapes[idx])
                w_val = final_x[start:start + size].reshape(shapes[idx]).astype(np.float32)
                self.sess.run(w.assign(w_val))
                start += size
                idx += 1
            for b in self.biases[i]:
                size = np.prod(shapes[idx])
                b_val = final_x[start:start + size].reshape(shapes[idx]).astype(np.float32)
                self.sess.run(b.assign(b_val))
                start += size
                idx += 1

    def train(self, adam_iters, lr, use_lbfgs=True, lbfgs_maxiter=100, lbfgs_timeout=600):
        print(f"    Training: {self.loss_type.upper()} loss + PDE (weight={self.pde_weight})")
        self.train_adam(adam_iters, lr)
        if use_lbfgs:
            self.train_lbfgs_with_timeout(maxiter=lbfgs_maxiter, timeout_seconds=lbfgs_timeout)

    def sieve(self, k=2.0):
        x_f = np.linspace(self.lb[0], self.ub[0], 100).reshape(-1, 1)
        err = self.sess.run(self.err, {self.x_tf: self.X, self.u_tf: self.u, self.x_f_tf: x_f}).ravel()
        sigma = np.median(np.abs(err)) / (math.sqrt(2) * erfinv(0.5))
        return err <= k * sigma

    def predict(self, x):
        x_f = np.linspace(self.lb[0], self.ub[0], 100).reshape(-1, 1)
        return self.sess.run(self.pred, {self.x_tf: x, self.x_f_tf: x_f})


def split_into_windows(data, size=64, overlap=0.5):
    stride = int(size * (1 - overlap))
    windows = []
    for s in range(0, len(data) - size + 1, stride):
        windows.append({"start": s, "end": s + size, "data": data[s:s + size]})
    return windows


def align_overlap(prev_pred, curr_pred, overlap=32, prev_shift=0, momentum=0.7, max_shift=8):
    a = prev_pred.ravel()
    b = curr_pred.ravel()
    best_shift, best_score = 0, -1e9
    for shift in range(-max_shift, max_shift + 1):
        bb = np.roll(b, shift)
        corr = np.corrcoef(a[-overlap:], bb[:overlap])[0, 1]
        score = corr - 0.05 * abs(shift - prev_shift)
        if score > best_score:
            best_score, best_shift = score, shift
    smoothed = momentum * prev_shift + (1 - momentum) * best_shift
    return np.roll(b, int(round(smoothed))).reshape(-1, 1), smoothed


def process_window(data, idx, global_mean, global_std, global_freqs, global_phases):
    N = len(data)
    t = np.linspace(0, 1, N).reshape(-1, 1)
    u_clean = data.reshape(-1, 1)

    u_corrupt, labels, _ = inject_anomalies(u_clean.ravel(), anomaly_ratio=CONFIG["anomaly_ratio"],
                                            seed=CONFIG["seed"] + idx)
    u_corrupt = u_corrupt.reshape(-1, 1)
    u_norm = (u_corrupt - global_mean) / (global_std + 1e-8)

    freqs, phases = adapt_frequencies(global_freqs, global_phases, u_clean.ravel(), alpha=CONFIG["freq_alpha"])
    lb, ub = np.array([0.0]), np.array([1.0])

    tf.reset_default_graph()
    model1 = AdaptiveFreqPINN_PDE(t, u_norm, freqs, phases, CONFIG["layers"], lb, ub,
                                  loss_type='l1', pde_weight=CONFIG["pde_weight"])
    model1.train(CONFIG["adam1"], CONFIG["lr"], CONFIG["use_lbfgs"],
                 CONFIG["lbfgs_maxiter"], CONFIG["lbfgs_timeout"])
    keep = model1.sieve(CONFIG["mad_k"])

    tf.reset_default_graph()
    model2 = AdaptiveFreqPINN_PDE(t[keep], u_norm[keep], freqs, phases, CONFIG["layers"], lb, ub,
                                  loss_type='l2', pde_weight=CONFIG["pde_weight"])
    model2.train(CONFIG["adam2"], CONFIG["lr"] * 0.2, CONFIG["use_lbfgs"],
                 CONFIG["lbfgs_maxiter"] // 2, CONFIG["lbfgs_timeout"])

    pred_norm = model2.predict(t)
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
        "pred": pred_aligned, "corr": recon_metrics["correlation"],
        "rel_error": recon_metrics["relative_error_percent"], "consistency": recon_metrics["consistency"],
        "accuracy": det_metrics["accuracy"], "precision": det_metrics["precision"],
        "recall": det_metrics["recall"], "f1": det_metrics["f1_score"],
        "tp": det_metrics["tp"], "fp": det_metrics["fp"], "fn": det_metrics["fn"], "tn": det_metrics["tn"]
    }


if __name__ == "__main__":
    path = pathlib.Path(SAVE)
    path.mkdir(parents=True, exist_ok=True)

    print("ABLATION E3: Windowed + Adaptive Frequency + PDE Constraint")
    print(f"Windows: {MAX_WINDOWS} (size={WINDOW}, overlap={OVERLAP})")
    print(f"Frequency alpha: {CONFIG['freq_alpha']}")
    print(f"PDE weight: {CONFIG['pde_weight']}")
    print(f"L-BFGS timeout: {CONFIG['lbfgs_timeout']}s")

    _, u_full = load_microseismic_file(FILE)
    u_full = u_full.ravel()
    global_mean, global_std = np.mean(u_full), np.std(u_full)

    global_features, _ = extract_spectral_features(u_full, K=K_FREQS, zero_padding=4)
    global_freqs = [f["freq"] for f in global_features]
    global_phases = [f["phase"] for f in global_features]
    print(f"Global frequencies: {[round(f, 2) for f in global_freqs]} Hz")

    windows = split_into_windows(u_full, WINDOW, OVERLAP)[:MAX_WINDOWS]
    print(f"Total windows: {len(windows)}")

    all_results, prev_pred, prev_shift = [], None, 0

    for i, w in enumerate(windows):
        print(f"\nWindow {i + 1}/{len(windows)}")
        res = process_window(w["data"], i, global_mean, global_std, global_freqs, global_phases)
        res["start"], res["end"] = w["start"], w["end"]

        if prev_pred is not None:
            aligned, prev_shift = align_overlap(prev_pred, res["pred"], overlap=int(WINDOW * OVERLAP),
                                                prev_shift=prev_shift)
            res["pred"] = aligned

        prev_pred = res["pred"]
        all_results.append(res)
        print(f"  Corr={res['corr']:.4f}, F1={res['f1'] * 100:.2f}%")

    # 拼接
    stitched = np.zeros(len(u_full))
    weights = np.zeros(len(u_full))
    win = np.hanning(WINDOW)
    for r in all_results:
        s, e = r["start"], r["end"]
        stitched[s:e] += r["pred"].ravel() * win
        weights[s:e] += win
    stitched /= (weights + 1e-8)
    valid_len = windows[-1]["end"]

    lr_global = LinearRegression()
    lr_global.fit(stitched[:valid_len].reshape(-1, 1), u_full[:valid_len].reshape(-1, 1))
    stitched_aligned = lr_global.predict(stitched[:valid_len].reshape(-1, 1)).ravel()

    u_orig = u_full[:valid_len] - np.mean(u_full[:valid_len])
    u_pred = stitched_aligned - np.mean(stitched_aligned)
    full_corr = np.corrcoef(u_orig, u_pred)[0, 1]
    full_rel_error = np.linalg.norm(u_orig - u_pred) / (np.linalg.norm(u_orig) + 1e-8) * 100

    avg_accuracy = np.mean([r["accuracy"] for r in all_results])
    avg_precision = np.mean([r["precision"] for r in all_results])
    avg_recall = np.mean([r["recall"] for r in all_results])
    avg_f1 = np.mean([r["f1"] for r in all_results])
    total_tp = sum([r["tp"] for r in all_results])
    total_fp = sum([r["fp"] for r in all_results])
    total_fn = sum([r["fn"] for r in all_results])
    total_tn = sum([r["tn"] for r in all_results])

    print("\nABLATION E3 RESULTS (With PDE)")
    print(f"Accuracy:     {avg_accuracy * 100:.2f}%")
    print(f"Precision:    {avg_precision * 100:.2f}%")
    print(f"Recall:       {avg_recall * 100:.2f}%")
    print(f"F1-Score:     {avg_f1 * 100:.2f}%")
    print(f"Consistency:  {full_corr * 100:.2f}%")
    print(f"Rel Error:    {full_rel_error:.2f}%")
    print(f"\nConfusion Matrix (Total):")
    print(f"  TP: {total_tp}, FP: {total_fp}")
    print(f"  FN: {total_fn}, TN: {total_tn}")

    results = {
        "method": "E3_with_pde",
        "config": CONFIG,
        "accuracy": float(avg_accuracy), "precision": float(avg_precision),
        "recall": float(avg_recall), "f1_score": float(avg_f1),
        "consistency": float(full_corr), "relative_error": float(full_rel_error),
        "tp": int(total_tp), "fp": int(total_fp), "fn": int(total_fn), "tn": int(total_tn)
    }
    with open(str(path / "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes[0, 0].plot(u_orig, color="gray", alpha=0.7, label="Original")
    axes[0, 0].plot(u_pred, color="blue", linewidth=2, label="Recovered")
    axes[0, 0].set_title(f"E3: With PDE - Corr: {full_corr:.4f}")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    corrs = [r["corr"] for r in all_results]
    axes[0, 1].bar(range(1, len(corrs) + 1), corrs, color="steelblue")
    axes[0, 1].axhline(y=np.mean(corrs), color="r", linestyle="--", label=f"Mean: {np.mean(corrs):.4f}")
    axes[0, 1].set_title("Correlation per Window")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    f1s = [r["f1"] * 100 for r in all_results]
    axes[1, 0].bar(range(1, len(f1s) + 1), f1s, color="coral")
    axes[1, 0].axhline(y=avg_f1 * 100, color="r", linestyle="--", label=f"Mean: {avg_f1 * 100:.1f}%")
    axes[1, 0].set_title("F1-Score per Window")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].axis("off")
    table_data = [
        ["Metric", "Value"],
        ["Accuracy", f"{avg_accuracy * 100:.2f}%"],
        ["Precision", f"{avg_precision * 100:.2f}%"],
        ["Recall", f"{avg_recall * 100:.2f}%"],
        ["F1-Score", f"{avg_f1 * 100:.2f}%"],
        ["Consistency", f"{full_corr * 100:.2f}%"],
        ["Rel Error", f"{full_rel_error:.2f}%"],
    ]
    table = axes[1, 1].table(cellText=table_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.5, 2.0)

    plt.tight_layout()
    plt.savefig(str(path / "results.png"), dpi=150)
    plt.close()

    print(f"\nSaved: {path}")