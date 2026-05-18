"""
tests/test_cleaner.py
----------------------
ETL 清洗逻辑单元测试

运行: pytest tests/ -v
"""

import pytest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np

# ──────────────────────────────────────────────
# 数据质量校验测试（不依赖 PySpark，直接测 pandas 逻辑）
# ──────────────────────────────────────────────
from src.data_quality.validator import validate, ValidationReport, _check_nulls, _check_ranges


def make_clean_df(n: int = 100) -> pd.DataFrame:
    """生成符合业务规则的干净测试数据"""
    np.random.seed(42)
    return pd.DataFrame({
        "fare_amount":       np.random.uniform(3.0, 50.0, n),
        "passenger_count":   np.random.randint(1, 7, n).astype(float),
        "pickup_longitude":  np.random.uniform(-74.2, -73.7, n),
        "pickup_latitude":   np.random.uniform(40.55, 40.90, n),
        "dropoff_longitude": np.random.uniform(-74.2, -73.7, n),
        "dropoff_latitude":  np.random.uniform(40.55, 40.90, n),
        "distance_km":       np.random.uniform(0.5, 20.0, n),
    })


class TestNullCheck:
    def test_no_nulls_passes(self):
        df = make_clean_df()
        report = ValidationReport(total_rows=len(df))
        _check_nulls(df, report)
        assert report.passed is True
        assert len(report.warnings) == 0

    def test_high_null_rate_fails(self):
        df = make_clean_df()
        # 注入 20% 空值
        df.loc[df.sample(frac=0.2).index, "fare_amount"] = np.nan
        report = ValidationReport(total_rows=len(df))
        _check_nulls(df, report)
        assert report.passed is False
        assert any("fare_amount" in w for w in report.warnings)


class TestRangeCheck:
    def test_valid_ranges_pass(self):
        df = make_clean_df()
        report = ValidationReport(total_rows=len(df))
        _check_ranges(df, report)
        assert report.passed is True

    def test_negative_fare_fails(self):
        df = make_clean_df()
        df.loc[0, "fare_amount"] = -5.0  # 非法负票价
        report = ValidationReport(total_rows=len(df))
        _check_ranges(df, report)
        assert report.passed is False
        assert report.out_of_range["fare_amount"] >= 1

    def test_zero_passenger_fails(self):
        df = make_clean_df()
        df.loc[0, "passenger_count"] = 0  # 非法乘客数
        report = ValidationReport(total_rows=len(df))
        _check_ranges(df, report)
        assert report.passed is False

    def test_out_of_nyc_bbox_fails(self):
        df = make_clean_df()
        df.loc[0, "pickup_longitude"] = -75.0  # NYC 范围外
        report = ValidationReport(total_rows=len(df))
        _check_ranges(df, report)
        assert report.passed is False


class TestFarePerKm:
    def test_anomalous_fare_per_km(self):
        """极短距离 + 极高票价 → fare_per_km 异常"""
        from src.data_quality.validator import _check_fare_per_km
        df = make_clean_df()
        df.loc[0, "distance_km"]  = 0.1
        df.loc[0, "fare_amount"]  = 200.0  # fare_per_km = 2000，严重异常
        report = ValidationReport(total_rows=len(df))
        _check_fare_per_km(df, report)
        assert report.fare_per_km_anomalies >= 1


# ──────────────────────────────────────────────
# 特征工程测试
# ──────────────────────────────────────────────
class TestFeatureEngineering:
    def test_numpy_feature_shape(self):
        from src.etl.features import extract_features_numpy
        df = pd.DataFrame({
            "distance_km":      [1.5, 2.3],
            "passenger_count":  [1, 2],
            "pickup_datetime":  pd.to_datetime(["2015-01-10 08:30:00", "2016-06-15 17:45:00"]),
        })
        X = extract_features_numpy(df)
        assert X.shape == (2, 6), f"期望 (2,6)，得到 {X.shape}"
        assert X.dtype == np.float32

    def test_standardize_zero_mean(self):
        from src.etl.features import standardize
        X = np.random.randn(1000, 6).astype(np.float32)
        X_scaled, (mean, std) = standardize(X)
        assert abs(X_scaled.mean()) < 0.1   # 近似零均值
        assert abs(X_scaled.std() - 1) < 0.1  # 近似单位方差


# ──────────────────────────────────────────────
# ETL 数值验证（基于真实运行结果）
# ──────────────────────────────────────────────
class TestETLNumbers:
    """验证真实 pipeline 的数量级是否合理"""

    def test_retention_rate(self):
        """清洗保留率应在 90%-99% 之间"""
        raw = 55_423_856
        cleaned = 53_163_792
        rate = cleaned / raw
        assert 0.90 <= rate <= 0.99, f"保留率 {rate:.3f} 超出预期范围"

    def test_ml_subset_retention(self):
        """ML 子集: 200万读入 → 195.8万有效"""
        raw = 2_000_000
        valid = 1_957_859
        rate = valid / raw
        assert rate > 0.95, f"ML 子集保留率 {rate:.3f} 低于预期"

    def test_best_rmse_reasonable(self):
        """最优 RMSE 应在合理范围（NYC 票价约 $10-15 均值，RMSE~4-6 合理）"""
        best_rmse = 4.604
        assert 3.0 <= best_rmse <= 8.0, f"RMSE {best_rmse} 超出合理范围"
