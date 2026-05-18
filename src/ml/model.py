"""
src/ml/model.py
----------------
MLP 回归模型（对应 FinalReport V1-V6 共用架构）

架构: Input(6) → Linear(1024) → ReLU → Linear(1024) → ReLU → Linear(1024) → ReLU → Linear(1)

参数量:
  Layer 1: 6×1024 + 1024    =    7,168
  Layer 2: 1024×1024 + 1024 = 1,049,600
  Layer 3: 1024×1024 + 1024 = 1,049,600
  Layer 4: 1024×1    + 1    =    1,025
  Total:                      2,107,393
"""

import torch
import torch.nn as nn


class TaxiMLP(nn.Module):
    """
    4层 MLP 回归模型，预测 NYC 出租车票价

    训练配置（FinalReport 实验参数）:
        optimizer : Adam, lr=0.001
        loss      : MSE
        batch_size: 4096
        epochs    : 5
    """

    def __init__(self, input_dim: int = 6, hidden_dim: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def build_model(device: str = "cpu") -> TaxiMLP:
    """
    创建并初始化模型

    Args:
        device: "cpu" 或 "cuda"（V6 GPU 版本）
    """
    model = TaxiMLP()
    return model.to(device)


if __name__ == "__main__":
    model = build_model()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")  # 2,107,393
    print(model)
