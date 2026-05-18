"""
src/etl/gold_aggregator.py
---------------------------
Gold 层聚合：从 Silver 层 Parquet 生成两张下游表

1. monthly_fare_summary  —— 月度业务指标聚合（供 BI / 报表使用）
2. ml_features           —— 建模特征宽表（供 ML pipeline 使用）

使用方式:
    from src.etl.gold_aggregator import build_gold_layer
    build_gold_layer(spark, silver_path, gold_base)
"""

import logging
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, count, avg, stddev, min as spark_min, max as spark_max,
    year, month, hour, dayofweek, percentile_approx
)

logger = logging.getLogger(__name__)


def build_monthly_summary(silver_df: DataFrame) -> DataFrame:
    """
    Gold 表 1: 月度票价汇总

    粒度: (pickup_year, pickup_month)
    用途: BI 报表、业务监控、趋势分析

    字段:
        trip_count       行程量
        avg_fare         平均票价
        avg_distance_km  平均距离
        avg_fare_per_km  平均单价
        p50_fare         票价中位数
        p99_fare         票价 P99
        avg_passengers   平均乘客数
    """
    return (
        silver_df
        .groupBy("pickup_year", "pickup_month")
        .agg(
            count("*").alias("trip_count"),
            avg("fare_amount").alias("avg_fare"),
            avg("distance_km").alias("avg_distance_km"),
            avg("fare_per_km").alias("avg_fare_per_km"),
            percentile_approx("fare_amount", 0.50).alias("p50_fare"),
            percentile_approx("fare_amount", 0.99).alias("p99_fare"),
            avg("passenger_count").alias("avg_passengers"),
        )
        .orderBy("pickup_year", "pickup_month")
    )


def build_ml_features(silver_df: DataFrame) -> DataFrame:
    """
    Gold 表 2: 建模特征宽表

    对应 FinalReport 中的 6 维特征向量，直接给 ML pipeline 消费，
    避免每次训练都重新从 Silver 层做特征工程。

    特征列:
        distance_km      行程距离
        passenger_count  乘客数
        pickup_hour      上车小时
        day_of_week      星期（0=周一）
        pickup_month     月份
        pickup_year      年份
        fare_amount      目标变量
    """
    return (
        silver_df
        .withColumn("pickup_hour", hour(col("pickup_datetime_parsed")))
        .withColumn("day_of_week", dayofweek(col("pickup_datetime_parsed")))
        .select(
            "distance_km",
            "passenger_count",
            "pickup_hour",
            "day_of_week",
            "pickup_month",
            "pickup_year",
            "fare_amount",   # target
        )
    )


def build_gold_layer(
    spark: SparkSession,
    silver_path: str,
    gold_base: str,
) -> dict:
    """
    读取 Silver 层 Parquet，生成两张 Gold 表并写出

    Args:
        spark       : SparkSession
        silver_path : Silver Parquet 路径（partitioned by year/month）
        gold_base   : Gold 层根目录

    Returns:
        {"monthly_summary": row_count, "ml_features": row_count}
    """
    logger.info(f"读取 Silver 层: {silver_path}")
    silver_df = spark.read.parquet(silver_path)

    # 还原 pickup_datetime_parsed（Silver 层保存了 pickup_datetime 字符串）
    from pyspark.sql.functions import to_timestamp
    silver_df = silver_df.withColumn(
        "pickup_datetime_parsed",
        to_timestamp(col("pickup_datetime"), "yyyy-MM-dd HH:mm:ss 'UTC'")
    )

    # Gold 表 1: 月度汇总
    monthly_path = f"{gold_base}/monthly_fare_summary"
    monthly_df = build_monthly_summary(silver_df)
    monthly_df.write.mode("overwrite").parquet(monthly_path)
    monthly_count = monthly_df.count()
    logger.info(f"monthly_fare_summary 写入: {monthly_path} ({monthly_count} 行)")

    # Gold 表 2: ML 特征宽表
    features_path = f"{gold_base}/ml_features"
    features_df = build_ml_features(silver_df)
    features_df.write.mode("overwrite").parquet(features_path)
    features_count = features_df.count()
    logger.info(f"ml_features 写入: {features_path} ({features_count} 行)")

    return {
        "monthly_summary": monthly_count,
        "ml_features": features_count,
    }
