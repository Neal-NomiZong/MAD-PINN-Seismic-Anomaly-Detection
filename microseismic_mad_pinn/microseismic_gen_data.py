import numpy as np
import os
import suppress_warnings

def load_microseismic_file(filepath):
    """
    从txt文件读取微动波形数据
    返回: t (归一化时间), u (原始振幅)
    """
    with open(filepath, 'r') as f:
        lines = f.readlines()

    u_raw = np.array([float(line.strip()) for line in lines if line.strip()])

    # 时间坐标归一化到 [0, 1]
    t = np.linspace(0, 1, len(u_raw)).reshape(-1, 1)
    u = u_raw.reshape(-1, 1)

    return t, u


def get_microseismic_data(N=None, file_path=None, noise_type="none", sigma=0.1,
                          size=-1, seed=0, normalize=True):
    """
    加载微震数据，可选添加人工噪声

    参数:
        N: 采样点数（None表示使用全部）
        file_path: txt文件路径
        noise_type: "none", "normal", "contamined", "t1", "outlinear"
        sigma: 噪声水平（相对于数据标准差）
        size: outlinear类型的异常点数量
        seed: 随机种子
        normalize: 是否对振幅做Z-score标准化

    返回:
        t: 时间坐标 (N, 1)
        u: 振幅 (N, 1)
    """
    np.random.seed(seed)

    # 默认使用第一个文件
    if file_path is None:
        file_path = './data/signals/1.txt'

    t_full, u_full = load_microseismic_file(file_path)

    # 标准化（使网络训练更稳定）
    if normalize:
        u_mean = np.mean(u_full)
        u_std = np.std(u_full)
        u_full = (u_full - u_mean) / (u_std + 1e-8)
    else:
        u_mean, u_std = 0.0, 1.0

    # 采样
    if N is not None and N < len(t_full):
        idx = np.random.choice(len(t_full), N, replace=False)
        idx = np.sort(idx)  # 保持时间顺序
        t = t_full[idx]
        u = u_full[idx]
    else:
        t = t_full
        u = u_full
        N = len(t)

    u = u.ravel()
    sigma_val = sigma * np.std(u)

    if noise_type == "none":
        return t, u[:, None]

    elif noise_type == "normal":
        eps = np.random.randn(N) * sigma_val
        return t, (u + eps)[:, None]

    elif noise_type == "contamined":
        eps = np.random.randn(N) * sigma_val
        contam_idx = np.random.choice(N, size=N // 5, replace=False)
        eps[contam_idx] = np.random.randn(len(contam_idx)) * sigma_val * 10
        return t, (u + eps)[:, None]

    elif noise_type == "t1":
        eps = np.random.standard_cauchy(N) * sigma_val
        return t, (u + eps)[:, None]

    elif noise_type == 'outlinear':
        eps = np.random.randn(N) * sigma_val
        if size < 0:
            size = N // 10
        idx = np.random.choice(N, size=size, replace=False)
        u = u + eps
        u[idx] = 10.0  # 异常尖峰
        return t, u[:, None]

    else:
        raise NotImplementedError(f'noise type {noise_type} not implemented.')


def get_truth_from_file(file_path, N=None, normalize=True):
    """
    获取无噪声的真实数据（用于评估）
    """
    return get_microseismic_data(N=N, file_path=file_path, noise_type="none",
                                 normalize=normalize)


if __name__ == '__main__':
    import matplotlib.pyplot as plt

    # 测试数据加载
    t, u = get_microseismic_data(N=500, file_path='./data/signals/1.txt',
                                 noise_type='none', normalize=True)

    plt.figure(figsize=(12, 4))
    plt.plot(t, u, 'b-', linewidth=1)
    plt.xlabel('Normalized Time')
    plt.ylabel('Normalized Amplitude')
    plt.title('Microseismic Waveform (1.txt)')
    plt.tight_layout()
    plt.savefig('microseismic_sample.png', dpi=150)
    plt.show()

    print(f"Data shape: {u.shape}")
    print(f"Time range: [{t.min():.3f}, {t.max():.3f}]")
    print(f"Amplitude range: [{u.min():.3f}, {u.max():.3f}]")