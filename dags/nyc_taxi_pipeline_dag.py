"""
dags/nyc_taxi_pipeline_dag.py
-------------------------------
NYC Taxi Pipeline — Airflow DAG（Orchestration Demo）

⚠️  This DAG is a local reproducible orchestration demo.
    PythonOperator tasks are used here to show task boundaries and
    dependency flow in a single-machine portfolio project. It is not
    intended to represent production Airflow scheduling or deployment.

DAG 结构:
    etl_pyspark → data_quality → gold_aggregation → notify

    etl_pyspark     : Bronze → Silver（4 阶段清洗，partitionBy year/month）
    data_quality    : 本地 demo 校验 Silver 预览样本，失败则阻断下游
    gold_aggregation: Silver → Gold（月度汇总 + ML 特征宽表）
    notify          : 打印结果摘要（可对接钉钉/企业微信）
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

DEFAULT_ARGS = {
    "owner":            "yukang_zhu",
    "depends_on_past":  False,
    "email_on_failure": False,
    "retries":          1,
    "retry_delay":      timedelta(minutes=5),
}

SILVER_PATH = "data/processed/silver/train_clean"
GOLD_BASE   = "data/processed/gold"
SAMPLE_PATH = "data/sample/clean_preview.csv"


def run_pyspark_etl(**context):
    """Bronze → Silver: 55.4M 行 → 53.2M 行，partitionBy(year, month)"""
    from pyspark.sql import SparkSession
    from src.etl.cleaner import run_full_pipeline, save_outputs

    spark = (
        SparkSession.builder
        .appName("nyc_taxi_etl")
        .master("local[*]")
        .config("spark.driver.memory",          "4g")
        .config("spark.executor.memory",         "4g")
        .config("spark.sql.shuffle.partitions", "50")
        .getOrCreate()
    )
    df = spark.read.option("header", True).option("inferSchema", True).csv("data/raw/train.csv")
    df_clean = run_full_pipeline(df)
    final_count = save_outputs(df_clean, SILVER_PATH, SAMPLE_PATH)
    spark.stop()

    context["ti"].xcom_push(key="silver_row_count", value=final_count)
    print(f"ETL 完成: {final_count:,} 行 → Silver")


def run_data_quality(**context):
    """本地 demo 校验 Silver 预览样本；失败抛异常，阻断 gold_aggregation"""
    from src.data_quality.validator import validate, print_report

    # Local demo: run a lightweight quality gate on the Silver preview sample.
    # This repo does not implement full validation over every Silver Parquet partition.
    report = validate(path=SAMPLE_PATH, fmt="csv", sample_n=10_000)
    print_report(report)
    if not report.passed:
        raise ValueError(f"数据质量校验失败: {report.warnings}")

    silver_count = context["ti"].xcom_pull(task_ids="etl_pyspark", key="silver_row_count")
    print(f"Silver 行数 (XCom): {silver_count:,}")


def run_gold_aggregation(**context):
    """Silver → Gold: 月度汇总 + ML 特征宽表"""
    from pyspark.sql import SparkSession
    from src.etl.gold_aggregator import build_gold_layer

    spark = (
        SparkSession.builder
        .appName("nyc_taxi_gold")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    counts = build_gold_layer(spark, SILVER_PATH, GOLD_BASE)
    spark.stop()

    context["ti"].xcom_push(key="gold_counts", value=str(counts))
    print(f"Gold 写入完成: {counts}")


def send_notification(**context):
    silver_count = context["ti"].xcom_pull(task_ids="etl_pyspark", key="silver_row_count")
    gold_counts  = context["ti"].xcom_pull(task_ids="gold_aggregation", key="gold_counts")
    print(
        f"✅ NYC Taxi Pipeline 完成\n"
        f"  日期:         {context['ds']}\n"
        f"  Silver 行数:  {silver_count:,}\n"
        f"  Gold 输出:    {gold_counts}\n"
        f"  数据质量:     PASSED"
    )
    # Local demo only: no external notification integration is configured.


with DAG(
    dag_id="nyc_taxi_pipeline",
    default_args=DEFAULT_ARGS,
    description="NYC Taxi DE Pipeline orchestration demo (Bronze→Silver→Gold)",
    schedule_interval=None,
    start_date=days_ago(1),
    catchup=False,
    tags=["de", "pyspark", "nyc-taxi", "demo"],
) as dag:

    t_etl     = PythonOperator(task_id="etl_pyspark",       python_callable=run_pyspark_etl,      provide_context=True)
    t_quality = PythonOperator(task_id="data_quality",       python_callable=run_data_quality,     provide_context=True)
    t_gold    = PythonOperator(task_id="gold_aggregation",   python_callable=run_gold_aggregation, provide_context=True)
    t_notify  = PythonOperator(task_id="notify",             python_callable=send_notification,    provide_context=True)

    t_etl >> t_quality >> t_gold >> t_notify
