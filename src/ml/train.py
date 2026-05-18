"""
src/ml/train.py
----------------
训练 loop，支持 V1-V6 六个版本的切换

实验结果 (FinalReport):
  V1 纯Python  200k  RMSE=4.934  228.3 s/1M行
  V2 NumPy     200k  RMSE=4.915  138.8 s/1M行
  V5 多进程    2M    RMSE=4.604  102.0 s/1M行  ← 最优精度
  V6 GPU       2M    RMSE=4.622   15.1 s/1M行  ← 最快速度
"""

import logging
import time
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml.model import build_model

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 训练配置（与 FinalReport 对齐）
# ──────────────────────────────────────────────
DEFAULT_CONFIG = {
    "lr":         0.001,
    "epochs":     5,
    "batch_size": 4096,
}


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
) -> float:
    """单个 epoch 训练，返回 RMSE"""
    model.train()
    total_loss = 0.0
    total_n    = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        preds = model(X_batch)
        loss  = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        total_n    += len(y_batch)

    return math.sqrt(total_loss / total_n)


def run_training(
    X: np.ndarray,
    y: np.ndarray,
    device: str = "cpu",
    config: dict = None,
) -> dict:
    """
    完整训练流程

    Args:
        X      : shape (N, 6)，已标准化的特征矩阵
        y      : shape (N,)，票价目标值
        device : "cpu" 或 "cuda"
        config : 训练超参，默认使用 DEFAULT_CONFIG

    Returns:
        dict with keys: rmse_per_epoch, best_rmse, training_time_s
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    dataset  = TensorDataset(X_tensor, y_tensor)
    loader   = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True)

    model     = build_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.MSELoss()

    rmse_history = []
    t0 = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        rmse = train_epoch(model, loader, optimizer, criterion, device)
        rmse_history.append(rmse)
        logger.info(f"Epoch {epoch}/{cfg['epochs']}  RMSE={rmse:.4f}")

    elapsed = time.time() - t0
    best_rmse = min(rmse_history)
    n_millions = len(X) / 1e6
    efficiency = elapsed / n_millions if n_millions > 0 else 0

    logger.info(
        f"训练完成 | best_rmse={best_rmse:.4f} | "
        f"time={elapsed:.1f}s | efficiency={efficiency:.1f}s/1M行"
    )

    return {
        "rmse_per_epoch":  rmse_history,
        "best_rmse":       best_rmse,
        "training_time_s": elapsed,
        "efficiency_per_1m": efficiency,
        "model":           model,
    }
