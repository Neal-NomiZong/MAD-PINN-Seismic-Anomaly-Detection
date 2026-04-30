"""
数据增强模块
从真实微震波形提取频域特征，生成规则化波形
支持固定K值、自适应能量阈值、零填充提高频率分辨率
"""

import suppress_warnings
import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
import matplotlib.pyplot as plt


def extract_spectral_features_adaptive(waveform, fs=None, energy_threshold=0.95,
                                        low_freq_cutoff=None, zero_padding=4):
    """
    自适应提取频谱特征：保留累积能量达到阈值的所有频率分量

    参数:
        waveform: 原始波形数据 (1D array)
        fs: 采样频率（默认None，自动使用len(waveform)）
        energy_threshold: 能量阈值（默认0.95，保留95%能量）
        low_freq_cutoff: 只考虑低于此频率的分量（默认None，使用fs/2）
        zero_padding: 零填充倍数（默认4，提高频率分辨率）

    返回:
        features: list of dict, 每个包含 freq, amp, phase, energy_ratio
        metadata: dict, 包含统计信息
    """
    n = len(waveform)

    if fs is None:
        fs = n

    if low_freq_cutoff is None:
        low_freq_cutoff = fs / 2

    # 去趋势、加窗
    waveform_detrend = signal.detrend(waveform)
    window = signal.hann(n)
    waveform_windowed = waveform_detrend * window

    # 零填充提高频率分辨率
    n_padded = n * zero_padding
    fft_result = rfft(waveform_windowed, n=n_padded)
    freqs = rfftfreq(n_padded, d=1/fs)
    magnitude = np.abs(fft_result)
    phase = np.angle(fft_result)

    # 只考虑低频部分
    low_freq_mask = freqs <= low_freq_cutoff
    freqs_low = freqs[low_freq_mask]
    magnitude_low = magnitude[low_freq_mask]
    phase_low = phase[low_freq_mask]

    # 计算能量占比
    energy = magnitude_low ** 2
    total_energy = np.sum(energy)

    if total_energy == 0:
        return [], {'n_samples': n, 'fs': fs, 'K': 0, 'total_energy_retained': 0}

    # 按能量降序排序
    sorted_indices = np.argsort(energy)[::-1]
    sorted_energy = energy[sorted_indices]
    cumsum_energy = np.cumsum(sorted_energy) / total_energy

    # 找到达到阈值的最小K
    K = np.argmax(cumsum_energy >= energy_threshold) + 1
    K = max(K, 1)

    # 提取前K个分量
    features = []
    for i in range(K):
        idx = sorted_indices[i]
        features.append({
            'freq': float(freqs_low[idx]),
            'amp': float(magnitude_low[idx] / n * 2),
            'phase': float(phase_low[idx]),
            'energy_ratio': float(energy[idx] / total_energy)
        })

    features.sort(key=lambda x: x['freq'])

    total_energy_all = np.sum(magnitude ** 2)
    low_energy_all = np.sum(magnitude[low_freq_mask] ** 2)

    metadata = {
        'n_samples': n,
        'fs': fs,
        'K': K,
        'energy_threshold': energy_threshold,
        'total_energy_retained': float(cumsum_energy[K-1] if K > 0 else 0),
        'dominant_freq': float(freqs[np.argmax(magnitude[:n//2+1])]),
        'low_energy_ratio': float(low_energy_all / (total_energy_all + 1e-8)),
        'spectral_centroid': float(np.sum(freqs * magnitude) / (np.sum(magnitude) + 1e-8)),
        'zero_padding': zero_padding
    }

    return features, metadata


def extract_spectral_features(waveform, fs=None, K=5, low_freq_cutoff=None, zero_padding=4):
    """
    固定K值的频谱特征提取（兼容旧代码）

    参数:
        waveform: 原始波形数据 (1D array)
        fs: 采样频率（默认None，自动使用len(waveform)）
        K: 保留的主要频率分量数量
        low_freq_cutoff: 只考虑低于此频率的分量
        zero_padding: 零填充倍数

    返回:
        features: list of dict, 每个dict包含 freq, amp, phase
        metadata: dict, 包含统计信息
    """
    features_adaptive, metadata = extract_spectral_features_adaptive(
        waveform,
        fs=fs,
        energy_threshold=0.99,
        low_freq_cutoff=low_freq_cutoff,
        zero_padding=zero_padding
    )

    if len(features_adaptive) > K:
        features = features_adaptive[:K]
        metadata['K'] = K
        metadata['total_energy_retained'] = sum(f.get('energy_ratio', 0) for f in features)
    else:
        features = features_adaptive
        metadata['K'] = len(features)

    for f in features:
        f.pop('energy_ratio', None)

    return features, metadata


def generate_regularized_waveform(features, t, damping_type='none', gamma=0.3):
    u_syn = np.zeros_like(t)

    for f in features:
        freq = f['freq']
        amp = f['amp']
        phase = f['phase']

        if damping_type == 'uniform':
            damping = np.exp(-gamma * t)
        elif damping_type == 'proportional':
            damping = np.exp(-gamma * freq * t)
        else:
            damping = 1.0

        u_syn += amp * damping * np.sin(2 * np.pi * freq * t + phase)

    return u_syn


def inject_anomalies(waveform, anomaly_ratio=0.1, anomaly_types=None, seed=42):
    """
    向波形注入异常
    """
    np.random.seed(seed)

    if anomaly_types is None:
        anomaly_types = ['spike', 'amplitude']

    n = len(waveform)
    corrupted = waveform.copy()
    labels = np.zeros(n, dtype=int)

    n_anomalies = int(n * anomaly_ratio)
    anomaly_info = {'types': [], 'indices': [], 'params': []}

    for _ in range(n_anomalies):
        anomaly_type = np.random.choice(anomaly_types)
        anomaly_info['types'].append(anomaly_type)

        if anomaly_type == 'spike':
            idx = np.random.randint(0, n)
            magnitude = np.random.choice([-1, 1]) * np.random.uniform(8, 15) * np.std(waveform)
            corrupted[idx] += magnitude
            labels[idx] = 1
            anomaly_info['indices'].append(idx)
            anomaly_info['params'].append({'magnitude': float(magnitude)})

        elif anomaly_type == 'amplitude':
            length = np.random.randint(n // 20, n // 10)
            start = np.random.randint(0, n - length)
            factor = np.random.choice([0.1, 0.2, 4.0, 5.0])
            corrupted[start:start + length] *= factor
            labels[start:start + length] = 1
            anomaly_info['indices'].append((start, start + length))
            anomaly_info['params'].append({'factor': factor, 'length': length})

    return corrupted, labels, anomaly_info


def generate_augmented_dataset(real_data_file, N=500, anomaly_ratio=0.1,
                                damping_type='none', gamma=0.3, K=5, seed=42,
                                use_adaptive=False, energy_threshold=0.95,
                                zero_padding=4):
    """
    完整的数据增强流程
    """
    from microseismic_gen_data import load_microseismic_file

    t_full, u_full = load_microseismic_file(real_data_file)
    u_full = u_full.ravel()

    if use_adaptive:
        features, metadata = extract_spectral_features_adaptive(
            u_full,
            energy_threshold=energy_threshold,
            low_freq_cutoff=None,
            zero_padding=zero_padding
        )
        print(f"Adaptive extraction: retained {len(features)} components, "
              f"energy retained: {metadata['total_energy_retained']*100:.1f}%")
    else:
        features, metadata = extract_spectral_features(
            u_full, K=K, low_freq_cutoff=None, zero_padding=zero_padding
        )
        print(f"Fixed K={K}: extracted {len(features)} components")

    t = np.linspace(0, 1, N)

    u_clean = generate_regularized_waveform(features, t, damping_type=damping_type, gamma=gamma)

    u_corrupted, labels, anomaly_info = inject_anomalies(
        u_clean, anomaly_ratio=anomaly_ratio,
        anomaly_types=['spike', 'amplitude'], seed=seed
    )

    u_mean = np.mean(u_clean)
    u_std = np.std(u_clean)
    u_corrupted_norm = (u_corrupted - u_mean) / (u_std + 1e-8)
    u_clean_norm = (u_clean - u_mean) / (u_std + 1e-8)

    return (t.reshape(-1, 1),
            u_clean_norm.reshape(-1, 1),
            u_corrupted_norm.reshape(-1, 1),
            labels,
            features,
            metadata,
            anomaly_info)


def plot_augmentation_summary(t, u_clean, u_corrupted, labels, features, metadata, save_path):
    """绘制数据增强的完整可视化总结"""
    t = t.ravel()
    u_clean = u_clean.ravel()
    u_corrupted = u_corrupted.ravel()

    fig = plt.figure(figsize=(16, 12))

    ax1 = plt.subplot(3, 2, 1)
    ax1.plot(t, u_clean, 'b-', linewidth=1.5, label='Ground Truth')
    ax1.set_xlabel('Normalized Time')
    ax1.set_ylabel('Normalized Amplitude')
    ax1.set_title('Regularized Waveform (Ground Truth)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(3, 2, 2)
    ax2.plot(t, u_corrupted, 'gray', alpha=0.6, linewidth=1, label='Corrupted')
    if np.sum(labels) > 0:
        ax2.scatter(t[labels == 1], u_corrupted[labels == 1],
                    c='red', s=25, marker='x', alpha=0.8,
                    label=f'Anomalies ({np.sum(labels)})')
    ax2.set_xlabel('Normalized Time')
    ax2.set_ylabel('Normalized Amplitude')
    ax2.set_title(f'Corrupted Waveform (Anomaly Ratio: {np.sum(labels) / len(labels) * 100:.1f}%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    ax3 = plt.subplot(3, 2, 3)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(features)))
    for i, f in enumerate(features):
        ax3.axvline(x=f['freq'], color=colors[i], linestyle='--',
                    linewidth=2, label=f"f{i + 1}={f['freq']:.2f} Hz")
    ax3.set_xlim(0, max(30, max(f['freq'] for f in features) * 1.2))
    ax3.set_xlabel('Frequency (Hz)')
    ax3.set_ylabel('Relative Amplitude')
    ax3.set_title('Extracted Frequency Components')
    ax3.legend(loc='upper right')
    ax3.grid(True, alpha=0.3)

    ax4 = plt.subplot(3, 2, 4)
    ax4.axis('off')
    table_data = [['Component', 'Freq (Hz)', 'Amplitude']]
    for i, f in enumerate(features):
        table_data.append([f'f{i + 1}', f"{f['freq']:.2f}", f"{f['amp']:.3f}"])
    table = ax4.table(cellText=table_data, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    ax4.set_title('Extracted Frequency Features', pad=20)

    ax5 = plt.subplot(3, 2, 5)
    ax5.axis('off')
    metadata_text = (
        f"Metadata:\n"
        f"  Dominant Frequency: {metadata.get('dominant_freq', 0):.2f} Hz\n"
        f"  Low Energy Ratio: {metadata.get('low_energy_ratio', 0):.3f}\n"
        f"  Spectral Centroid: {metadata.get('spectral_centroid', 0):.2f} Hz\n"
        f"  Number of Components: {metadata.get('K', len(features))}\n"
        f"  Zero Padding: {metadata.get('zero_padding', 4)}x\n"
    )
    if 'total_energy_retained' in metadata:
        metadata_text += f"  Energy Retained: {metadata['total_energy_retained']*100:.1f}%\n"
    metadata_text += f"  Damping: none (pure sine)"

    ax5.text(0.1, 0.5, metadata_text, fontsize=12, verticalalignment='center',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax5.set_title('Dataset Metadata', pad=20)

    ax6 = plt.subplot(3, 2, 6)
    ax6.plot(t, u_clean, 'b-', linewidth=1.5, alpha=0.8, label='Ground Truth')
    ax6.plot(t, u_corrupted, 'gray', linewidth=1, alpha=0.5, label='Corrupted')
    ax6.set_xlabel('Normalized Time')
    ax6.set_ylabel('Normalized Amplitude')
    ax6.set_title('Comparison: Ground Truth vs Corrupted')
    ax6.legend()
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Augmentation summary saved to {save_path}")


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Zero-Padding Frequency Extraction")
    print("=" * 60)

    t, u_clean, u_corrupted, labels, features, metadata, _ = \
        generate_augmented_dataset(
            real_data_file='../data/signal/1.txt',
            N=500,
            anomaly_ratio=0.05,
            use_adaptive=False,
            K=5,
            zero_padding=4,
            seed=42
        )

    plot_augmentation_summary(t, u_clean, u_corrupted, labels, features, metadata,
                              'data_augmentation_summary.png')

    print(f"\nMetadata: {metadata}")
    print(f"Features extracted: {len(features)}")
    for i, f in enumerate(features):
        print(f"  Component {i+1}: freq={f['freq']:.2f} Hz, amp={f['amp']:.3f}")
    print(f"Anomalies injected: {np.sum(labels)} ({np.sum(labels)/len(labels)*100:.1f}%)")