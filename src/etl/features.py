"""
src/etl/features.py
--------------------
特征工程模块

从清洗后的 Silver 层数据提取建模特征，
对应 FinalReport 中 6 维特征向量的构建逻辑。
"""

import logging
import numpy as np
from numba import jit

logger = logging.getLogger(__name__)

# 6 维特征名（与 model.py 对齐）
FEATURE_NAMES = [
    "distance_km",
    "passenger_count",
    "pickup_hour",
    "day_of_week",
    "pickup_month",
    "pickup_year",
]


# ──────────────────────────────────────────────
# Numba JIT 版本（V4/V5/V6 使用，速度最快）
# 200k 行特征提取: 0.01s（vs V1 纯 Python 16.18s）
# ──────────────────────────────────────────────
@jit(nopython=True)
def _haversine_numba(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine 距离（km），Numba JIT 编译版"""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


@jit(nopython=True, parallel=False)
def extract_features_numba(
    distances: np.ndarray,
    passengers: np.ndarray,
    hours: np.ndarray,
    weekdays: np.ndarray,
    months: np.ndarray,
    years: np.ndarray,
) -> np.ndarray:
    """
    构造 6 维特征矩阵（Numba JIT 版）

    Args:
        各维度的 1D numpy array

    Returns:
        shape (N, 6) 的 float32 特征矩阵
    """
    N = len(distances)
    X = np.empty((N, 6), dtype=np.float32)
    for i in range(N):
        X[i, 0] = distances[i]
        X[i, 1] = passengers[i]
        X[i, 2] = hours[i]
        X[i, 3] = weekdays[i]
        X[i, 4] = months[i]
        X[i, 5] = years[i]
    return X


# ──────────────────────────────────────────────
# NumPy 向量化版本（V2 使用）
# ──────────────────────────────────────────────
def extract_features_numpy(df) -> np.ndarray:
    """
    构造 6 维特征矩阵（NumPy 向量化版）

    Args:
        df: pandas DataFrame，需含 distance_km, passenger_count,
            pickup_datetime 等字段

    Returns:
        shape (N, 6) 的 float32 特征矩阵
    """
    dt = df["pickup_datetime"].astype("datetime64[ns]")
    return np.column_stack([
        df["distance_km"].values,
        df["passenger_count"].values,
        dt.dt.hour.values,
        dt.dt.dayofweek.values,
        dt.dt.month.values,
        dt.dt.year.values,
    ]).astype(np.float32)


def standardize(X_train: np.ndarray, X_test: np.ndarray = None):
    """
    Z-score 标准化（用训练集统计量，避免 data leakage）

    Returns:
        X_train_scaled, X_test_scaled (若提供), (mean, std)
    """
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0) + 1e-8  # 防止除零

    X_train_scaled = (X_train - mean) / std
    logger.info(f"特征标准化完成，shape={X_train_scaled.shape}")

    if X_test is not None:
        X_test_scaled = (X_test - mean) / std
        return X_train_scaled, X_test_scaled, (mean, std)

    return X_train_scaled, (mean, std)
