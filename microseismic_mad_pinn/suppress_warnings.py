"""
禁用所有警告和冗余输出（暴力版）
"""

import warnings
warnings.filterwarnings('ignore')

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import sys

# 保存原始 stderr
_original_stderr = sys.stderr

# 创建一个空文件对象
class NullWriter:
    def write(self, s):
        pass
    def flush(self):
        pass

# 在导入 TensorFlow 期间屏蔽 stderr
sys.stderr = NullWriter()
import tensorflow as tf
sys.stderr = _original_stderr  # 恢复

import logging
logging.getLogger('tensorflow').setLevel(logging.ERROR)
tf.get_logger().setLevel('ERROR')

import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

import numpy as np
np.seterr(all='ignore')