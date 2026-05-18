"""
src/data_quality/profiler.py
------------------------------
数据分布统计分析模块（Silver 层）

输出各字段的分布摘要，用于数仓运营监控和异常感知。
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

PROFILE_COLS = ["fare_amount", "distance_km", "passenger_count", "fare_per_km"]


def compute_profile(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算各字段分布统计

    Returns:
        DataFrame，index=字段名，columns=[count, mean, std, min, p25, p50, p75, p99, max]
    """
    rows = []
    for col in PROFILE_COLS:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        rows.append({
            "field": col,
            "count": len(s),
            "null_pct": round(df[col].isna().mean() * 100, 4),
            "mean":  round(s.mean(), 4),
            "std":   round(s.std(),  4),
            "min":   round(s.min(),  4),
            "p25":   round(s.quantile(0.25), 4),
            "p50":   round(s.quantile(0.50), 4),
            "p75":   round(s.quantile(0.75), 4),
            "p99":   round(s.quantile(0.99), 4),
            "max":   round(s.max(),  4),
        })
    return pd.DataFrame(rows).set_index("field")


def print_profile(profile: pd.DataFrame) -> None:
    """打印格式化的统计报告"""
    logger.info("\n" + "=" * 60)
    logger.info("  数据分布统计报告")
    logger.info("=" * 60)
    logger.info("\n" + profile.to_string())
    logger.info("=" * 60)


def detect_drift(
    current: pd.DataFrame,
    baseline: pd.DataFrame,
    threshold: float = 0.2,
) -> list:
    """
    简单均值漂移检测（对比当前批次 vs 历史基线）

    Args:
        current  : 当前批次 profile
        baseline : 历史基线 profile
        threshold: 均值变化超过此比例则告警（默认 20%）

    Returns:
        告警信息列表
    """
    warnings = []
    for field in current.index:
        if field not in baseline.index:
            continue
        cur_mean  = current.loc[field, "mean"]
        base_mean = baseline.loc[field, "mean"]
        if base_mean == 0:
            continue
        drift = abs(cur_mean - base_mean) / abs(base_mean)
        if drift > threshold:
            warnings.append(
                f"[DRIFT] {field}: 当前均值 {cur_mean:.4f} vs 基线 {base_mean:.4f} "
                f"漂移 {drift*100:.1f}%"
            )
    return warnings
