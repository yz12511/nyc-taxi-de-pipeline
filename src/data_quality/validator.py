"""
src/data_quality/validator.py
-------------------------------
Silver 层数据质量校验

使用方式:
    python -m src.data_quality.validator --input data/processed/train_clean_full.csv
    python -m src.data_quality.validator --input data/processed/train_clean_full/ --format parquet

退出码:
    0 = 通过
    1 = 有告警（字段空值/范围越界/fare_per_km 异常）
"""

import argparse
import logging
import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 业务规则（与 cleaner.py 对齐）
RANGE_RULES = {
    "fare_amount":       (2.5,   500.0),
    "passenger_count":   (1,     6),
    "pickup_longitude":  (-74.3, -73.6),
    "pickup_latitude":   (40.5,  40.95),
    "dropoff_longitude": (-74.3, -73.6),
    "dropoff_latitude":  (40.5,  40.95),
    "distance_km":       (0.0,   100.0),
}
FARE_PER_KM_RANGE = (0.5, 100.0)
NULL_RATE_THRESHOLD = 0.001  # 0.1%


@dataclass
class ValidationReport:
    total_rows: int = 0
    null_counts: dict = field(default_factory=dict)
    out_of_range: dict = field(default_factory=dict)
    fare_per_km_anomalies: int = 0
    passed: bool = True
    warnings: List[str] = field(default_factory=list)


def _check_nulls(df: pd.DataFrame, report: ValidationReport) -> None:
    for col in df.columns:
        null_pct = df[col].isna().mean()
        report.null_counts[col] = round(null_pct * 100, 4)
        if null_pct > NULL_RATE_THRESHOLD:
            msg = f"[NULL] {col} 空值率 {null_pct*100:.3f}% > 阈值 {NULL_RATE_THRESHOLD*100:.1f}%"
            report.warnings.append(msg)
            report.passed = False


def _check_ranges(df: pd.DataFrame, report: ValidationReport) -> None:
    for col, (lo, hi) in RANGE_RULES.items():
        if col not in df.columns:
            continue
        out = int(((df[col] < lo) | (df[col] > hi)).sum())
        report.out_of_range[col] = out
        if out > 0:
            msg = f"[RANGE] {col} 有 {out:,} 行超出范围 [{lo}, {hi}]"
            report.warnings.append(msg)
            report.passed = False


def _check_fare_per_km(df: pd.DataFrame, report: ValidationReport) -> None:
    if "fare_amount" not in df.columns or "distance_km" not in df.columns:
        return
    fpm = df["fare_amount"] / df["distance_km"].replace(0, np.nan)
    lo, hi = FARE_PER_KM_RANGE
    anomalies = int(((fpm < lo) | (fpm > hi)).sum())
    report.fare_per_km_anomalies = anomalies
    if anomalies > 0:
        msg = f"[FARE/KM] {anomalies:,} 行 fare_per_km 超出范围 [{lo}, {hi}]"
        report.warnings.append(msg)
        report.passed = False


def _read_csv_for_validation(path: str, sample_n: Optional[int]) -> pd.DataFrame:
    """
    读取 CSV 校验输入。

    兼容两种情况：
    1. 普通 CSV 文件，例如 data/sample/clean_preview.csv
    2. Spark write.csv(...) 生成的目录，例如 data/sample/clean_preview.csv/part-00000-*.csv
    """
    p = Path(path)
    if p.is_dir():
        part_files = sorted(p.glob("part-*.csv"))
        if not part_files:
            raise FileNotFoundError(f"未在 Spark CSV 目录中找到 part-*.csv 文件: {path}")

        frames = []
        remaining = sample_n
        for file in part_files:
            if remaining is not None and remaining <= 0:
                break
            nrows = remaining if remaining is not None else None
            chunk = pd.read_csv(file, nrows=nrows)
            frames.append(chunk)
            if remaining is not None:
                remaining -= len(chunk)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    return pd.read_csv(path, nrows=sample_n)


def validate(path: str, fmt: str = "csv", sample_n: int = 500_000) -> ValidationReport:
    """
    执行数据质量校验

    Args:
        path    : 数据文件路径；CSV 可以是普通文件或 Spark write.csv 输出目录
        fmt     : "csv" 或 "parquet"
        sample_n: 抽样行数（大文件快速校验，None=全量）
    """
    logger.info(f"加载数据: {path} (format={fmt}, sample={sample_n})")
    if fmt == "parquet":
        df = pd.read_parquet(path)
        if sample_n:
            df = df.sample(min(sample_n, len(df)), random_state=42)
    else:
        df = _read_csv_for_validation(path, sample_n)

    report = ValidationReport(total_rows=len(df))
    logger.info(f"已加载 {len(df):,} 行，开始校验...")

    _check_nulls(df, report)
    _check_ranges(df, report)
    _check_fare_per_km(df, report)

    return report


def print_report(report: ValidationReport) -> None:
    status = "✅ PASSED" if report.passed else "❌ FAILED"
    logger.info(f"\n{'='*55}")
    logger.info(f"  数据质量校验结果  {status}")
    logger.info(f"  总行数: {report.total_rows:,}")
    logger.info(f"{'='*55}")

    if report.warnings:
        for w in report.warnings:
            logger.warning(w)
    else:
        logger.info("  无告警，数据质量良好 ✓")

    logger.info(f"{'='*55}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NYC Taxi 数据质量校验")
    parser.add_argument("--input",  required=True)
    parser.add_argument("--format", default="csv", choices=["csv", "parquet"])
    parser.add_argument("--sample", type=int, default=500_000)
    args = parser.parse_args()

    report = validate(args.input, args.format, args.sample)
    print_report(report)
    sys.exit(0 if report.passed else 1)
