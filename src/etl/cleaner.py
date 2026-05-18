"""
src/etl/cleaner.py
------------------
PySpark ETL 清洗逻辑（基于真实 pipeline 封装）

数据规模:
  原始:   55,423,856 行
  清洗后: 53,163,792 行（保留率 95.9%）

清洗阶段:
  Stage 1: 基础过滤 + NYC 地理范围  → ~54,010,932 行
  Stage 2: Haversine 距离计算
  Stage 3: 距离异常过滤             → ~53,448,683 行
  Stage 4: fare_per_km 过滤         → 53,163,792 行

输出:
  Parquet (partitionBy year/month) + 10,000-row CSV preview sample
"""

import logging
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import (
    col, to_timestamp, radians, sin, cos, asin, sqrt, lit,
    year, month
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 配置常量（与 pipeline_config.yaml 对齐）
# ──────────────────────────────────────────────
NYC_LON_MIN, NYC_LON_MAX = -74.3, -73.6
NYC_LAT_MIN, NYC_LAT_MAX =  40.5,  40.95
EARTH_RADIUS_KM = 6371.0


def stage1_basic_filter(df: DataFrame) -> DataFrame:
    """
    Stage 1: 空值/重复值删除 + 业务规则 + NYC 地理范围

    Input:  55,423,856 行
    Output: ~54,010,932 行
    """
    df = (
        df
        .dropna()
        .dropDuplicates()
        .filter((col("fare_amount") >= 2.5) & (col("fare_amount") <= 500))
        .filter((col("passenger_count") >= 1) & (col("passenger_count") <= 6))
        .filter(col("pickup_longitude")  != 0)
        .filter(col("pickup_latitude")   != 0)
        .filter(col("dropoff_longitude") != 0)
        .filter(col("dropoff_latitude")  != 0)
        .filter(col("pickup_longitude").between(NYC_LON_MIN, NYC_LON_MAX))
        .filter(col("dropoff_longitude").between(NYC_LON_MIN, NYC_LON_MAX))
        .filter(col("pickup_latitude").between(NYC_LAT_MIN, NYC_LAT_MAX))
        .filter(col("dropoff_latitude").between(NYC_LAT_MIN, NYC_LAT_MAX))
        .withColumn(
            "pickup_datetime_parsed",
            to_timestamp(col("pickup_datetime"), "yyyy-MM-dd HH:mm:ss 'UTC'")
        )
        .filter(col("pickup_datetime_parsed").isNotNull())
    )
    return df


def stage2_haversine_distance(df: DataFrame) -> DataFrame:
    """
    Stage 2: Haversine 公式计算行程距离（km）

    使用 PySpark SQL Functions 而非 UDF，避免 JVM→Python 序列化开销，
    且支持 Catalyst 查询优化器 push-down。

    公式: d = 2R × arcsin(√(sin²(Δlat/2) + cos(lat1)·cos(lat2)·sin²(Δlon/2)))
    """
    return df.withColumn(
        "distance_km",
        lit(EARTH_RADIUS_KM) * asin(sqrt(
            sin(radians(col("dropoff_latitude")  - col("pickup_latitude"))  / 2) ** 2 +
            cos(radians(col("pickup_latitude")))  *
            cos(radians(col("dropoff_latitude"))) *
            sin(radians(col("dropoff_longitude") - col("pickup_longitude")) / 2) ** 2
        )) * lit(2.0)
    )


def stage3_distance_filter(df: DataFrame) -> DataFrame:
    """
    Stage 3: 距离异常过滤

    Input:  ~54,010,932 行
    Output: ~53,448,683 行

    过滤规则:
      · distance_km ∈ (0, 100]
      · 排除 distance < 0.2km 且 fare > $80（极短距离高票价噪声）
      · 排除 distance > 50km  且 fare < $5 （极长距离低票价噪声）
    """
    return (
        df
        .filter((col("distance_km") > 0) & (col("distance_km") <= 100))
        .filter(~((col("distance_km") < 0.2)  & (col("fare_amount") > 80)))
        .filter(~((col("distance_km") > 50.0) & (col("fare_amount") < 5)))
    )


def stage4_fare_per_km_filter(df: DataFrame) -> DataFrame:
    """
    Stage 4: fare_per_km 异常过滤 + 衍生字段 + 列选择

    Input:  ~53,448,683 行
    Output: 53,163,792 行

    新增 year/month 列用于 Parquet 分区写入。
    """
    df = df.withColumn("fare_per_km", col("fare_amount") / col("distance_km"))
    df = df.filter((col("fare_per_km") >= 0.5) & (col("fare_per_km") <= 100))

    # 提取时间维度，供下游分区和特征使用
    df = (
        df
        .withColumn("pickup_year",  year(col("pickup_datetime_parsed")))
        .withColumn("pickup_month", month(col("pickup_datetime_parsed")))
    )

    return df.select(
        "key",
        "fare_amount",
        "pickup_datetime",
        "pickup_year",
        "pickup_month",
        "pickup_longitude",
        "pickup_latitude",
        "dropoff_longitude",
        "dropoff_latitude",
        "passenger_count",
        "distance_km",
        "fare_per_km",
    )


def run_full_pipeline(df: DataFrame) -> DataFrame:
    """
    执行完整的 4 阶段清洗 pipeline

    ⚠️  注意: 不在中间阶段调用 count()，避免重复触发 Spark action。
        行数统计在调用方一次性完成，或通过 cache() + count() 按需获取。

    Args:
        df: 原始 SparkDataFrame（55,423,856 行）

    Returns:
        清洗后 DataFrame（53,163,792 行），未缓存，惰性求值
    """
    logger.info("ETL pipeline 开始")
    df = stage1_basic_filter(df)
    logger.info("Stage 1 完成: 基础过滤 + 地理范围")

    df = stage2_haversine_distance(df)
    logger.info("Stage 2 完成: Haversine 距离计算")

    df = stage3_distance_filter(df)
    logger.info("Stage 3 完成: 距离异常过滤")

    df = stage4_fare_per_km_filter(df)
    logger.info("Stage 4 完成: fare_per_km 过滤 + 列选择")

    return df


def save_outputs(df: DataFrame, parquet_path: str, csv_path: str) -> int:
    """
    保存清洗结果

    Parquet: partitionBy(pickup_year, pickup_month) — 便于下游按时间查询裁剪
    CSV:     10,000-row preview sample only; full output uses partitioned Parquet.

    Returns:
        最终行数（触发一次 count action）
    """
    # 缓存，避免 count + write 触发两次全量计算
    df = df.cache()
    final_count = df.count()
    logger.info(f"最终数据量: {final_count:,} 行")

    # Parquet 分区输出（Silver 层）
    (
        df.write
        .mode("overwrite")
        .partitionBy("pickup_year", "pickup_month")
        .parquet(parquet_path)
    )
    logger.info(f"Parquet 已写入: {parquet_path} (partitionBy year/month)")

    # CSV preview sample（仅 10,000 行，供快速检查；不对全量数据做单文件合并）
    (
        df.limit(10000)
        .drop("pickup_year", "pickup_month")
        .coalesce(1)
        .write.mode("overwrite")
        .option("header", True)
        .csv(csv_path)
    )
    logger.info(f"CSV preview sample 已写入: {csv_path} (10,000 rows)")

    df.unpersist()
    return final_count
