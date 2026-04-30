# MAD-PINN: Anomaly Detection & Reconstruction of Seismic Ambient Noise Waveforms

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.7](https://img.shields.io/badge/Python-3.7-blue.svg)](https://www.python.org/)
[![TensorFlow 1.15](https://img.shields.io/badge/TensorFlow-1.15-orange.svg)](https://www.tensorflow.org/)

Official implementation of the undergraduate thesis:

> **MAD-PINN-Based Method for Anomaly Detection and Reconstruction of Seismic Ambient Noise Waveforms**
>
> *Tianming Zong, supervised by Ruyun Tian*
>
> Reading Academy, Nanjing University of Information Science and Technology (NUIST)
>
> BSc Computer Science, April 2026

---

## Overview

This repository implements an improved **MAD-PINN (Median Absolute Deviation Physics-Informed Neural Network)** framework for seismic ambient noise waveform processing. The method addresses three key challenges:

- **Unlabeled data** — No ground-truth anomaly annotations available
- **Strong non-stationarity** — Statistical properties vary significantly over time
- **Continuous anomaly distribution** — Anomalies appear as time segments, not isolated points

### Key Innovations

| Innovation | Description |
|------------|-------------|
|  **Frequency-domain constraints** | Replace PDE constraints with sinusoidal basis functions via global spectral analysis |
|  **Sliding window strategy** | Overlapping short-time windows (W=64, r=0.5) for local stationarity |
|  **Frequency adaptation** | Global-local frequency fusion (α=0.7) with phase-locking for window continuity |
|  **Two-stage MAD-PINN** | Stage 1: LAD-PINN (L1 loss) + MAD criterion → Stage 2: OLS-PINN (L2 loss) |

### Performance

| Metric | Value |
|--------|-------|
| Accuracy | 96.25% |
| Precision | 77.34% |
| Recall | 96.67% |
| F1-Score | 85.33% |
| Reconstruction Consistency | 98.63% |
| Relative Error | 16.47% |

---

## Project Structure
├── README.md
├── .gitignore
├── LICENSE
├── requirements.txt
│
├── data/
│ ├── labels/
│ └── signal/
│ └── 1.txt
│
└── microseismic_mad_pinn/
├── suppress_warnings.py
├── microseismic_gen_data.py
├── data_augmentation.py
├── evaluation.py
├── final_method_1.py
├── ablation_no_window.py
├── ablation_no_adaptive_freq.py
├── ablation_with_pde.py
├── ols_pinn_pure_data_comparison.py
└── ols_pinn_frequency_comparison.py

text

---

## Requirements

- **Python**: 3.7
- **TensorFlow**: 1.15.0
- **IDE**: PyCharm (recommended)

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Neal-NomiZong/MAD-PINN-Seismic-Anomaly-Detection.git
cd MAD-PINN-Seismic-Anomaly-Detection
2. Install dependencies
bash
pip install -r requirements.txt
3. Prepare the dataset
Place the raw microseismic waveform data (1.txt) in data/signal/.

4. Run the final method
bash
cd microseismic_mad_pinn
python final_method_1.py
5. Run ablation experiments
bash
python ablation_no_window.py
python ablation_no_adaptive_freq.py
python ablation_with_pde.py
6. Run baseline methods for comparison
bash
python ols_pinn_pure_data_comparison.py
python ols_pinn_frequency_comparison.py
Citation
bibtex
@thesis{zong2026madpinn,
  title     = {MAD-PINN-Based Method for Anomaly Detection and Reconstruction of Seismic Ambient Noise Waveforms},
  author    = {Tianming Zong},
  school    = {Reading Academy, Nanjing University of Information Science and Technology},
  year      = {2026},
  type      = {Bachelor's Thesis}
}
Contact
Author: Tianming Zong

Supervisor: Ruyun Tian

Institution: Reading Academy, NUIST

License
This project is licensed under the MIT License.