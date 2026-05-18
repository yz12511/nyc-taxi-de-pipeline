# NYC Taxi Data Engineering Pipeline

A local reproducible portfolio project for a PySpark-based NYC Taxi data engineering pipeline. The project demonstrates large-scale batch cleaning, partitioned Parquet output, data quality checks, an Airflow orchestration demo, and a machine-learning optimization comparison.

This is not a production deployment, cloud cluster, or real-time pipeline. It is designed to be runnable and reviewable on a local machine with the raw NYC Taxi fare dataset available under `data/raw/`.

## Pipeline Overview

```text
Bronze: raw source data
  data/raw/train.csv
      |
      v
PySpark ETL
  notebooks/01_pyspark_etl.ipynb
  src/etl/cleaner.py
      |
      v
Silver: cleaned partitioned Parquet
  data/processed/silver/train_clean/
  partitioned by pickup_year / pickup_month
      |
      v
Data quality gate
  src/data_quality/validator.py
  sample-based validation on the 10,000-row CSV preview
      |
      v
Gold: downstream tables
  data/processed/gold/monthly_fare_summary/
  data/processed/gold/ml_features/
```

The Airflow DAG in `dags/nyc_taxi_pipeline_dag.py` wires these steps together as a local orchestration demo:

```text
etl_pyspark -> data_quality -> gold_aggregation -> notify
```

## Dataset Scale And Results

| Metric | Value |
| --- | ---: |
| Raw rows | 55,423,856 |
| Cleaned rows | 53,163,792 |
| Retention rate | 95.9% |
| Cleaning stages | 4 |
| Primary output | Partitioned Parquet |
| CSV output | 10,000-row preview sample only |
| Best RMSE | 4.6036 |
| Baseline throughput | 228.3 s / 1M rows |
| GPU throughput | 15.1 s / 1M rows |
| Approximate speedup | 15x |

## ETL Stages

| Stage | Purpose | Reported rows |
| --- | --- | ---: |
| 1 | Drop nulls and duplicates, apply fare/passenger/business filters, and keep trips within the NYC bounding box | 54,010,932 |
| 2 | Compute trip distance with the Haversine formula using PySpark SQL functions | 54,010,932 |
| 3 | Remove distance outliers and extreme short-distance/high-fare or long-distance/low-fare noise | 53,448,683 |
| 4 | Add `fare_per_km`, filter fare-per-km outliers, and derive `pickup_year` / `pickup_month` | 53,163,792 |

`src/etl/cleaner.py` writes the full cleaned dataset to Parquet with:

```python
partitionBy("pickup_year", "pickup_month")
```

It also writes a CSV preview with `limit(10000).coalesce(1)`. The CSV is intentionally only a small inspection sample; the full cleaned output is Parquet.

## Output Layout

| Layer | Path | Contents |
| --- | --- | --- |
| Bronze | `data/raw/train.csv` | Raw source CSV, kept unchanged |
| Silver | `data/processed/silver/train_clean/` | Cleaned Parquet, partitioned by `pickup_year` and `pickup_month` |
| Sample | `data/sample/clean_preview.csv/` | 10,000-row CSV preview written by Spark |
| Gold | `data/processed/gold/monthly_fare_summary/` | Monthly trip and fare summary |
| Gold | `data/processed/gold/ml_features/` | ML feature table for model experiments |

## Data Quality Checks

`src/data_quality/validator.py` performs lightweight quality checks with Pandas:

- Null-rate checks with a configurable threshold.
- Range checks for fare, passenger count, coordinates, and distance.
- Fare-per-kilometer anomaly checks.
- Support for Spark CSV output directories such as `data/sample/clean_preview.csv/`.

In the Airflow demo, this is a sample-based quality gate over the 10,000-row CSV preview. It is useful for local orchestration and portfolio review, but it is not a full production validation system over every Parquet partition.

## Airflow Orchestration Demo

The DAG is included to show orchestration flow, task boundaries, and failure behavior in a local environment. It uses Python tasks to demonstrate:

- Bronze to Silver ETL.
- Sample-based data quality validation.
- Silver to Gold aggregation.
- A simple terminal notification step.

Run it as a local demo with `airflow dags test`; the repo does not include production Airflow scheduling, managed infrastructure, or cloud deployment.

## ML Optimization Comparison

The ML notebook compares six implementations for feature extraction and model training with the same six-feature fare prediction setup:

Features:
`distance_km`, `passenger_count`, `pickup_hour`, `day_of_week`, `pickup_month`, `pickup_year`

Model:
MLP regression model with 6 inputs, hidden layers of 1024 units, ReLU activations, Adam optimizer, MSE loss, batch size 4096, and 5 epochs.

| Version | Rows | Feature extraction | Training | Throughput | RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Pure Python | 200,000 | 16.18 s | 29.47 s | 228.3 s / 1M rows | 4.9340 |
| V2 NumPy | 200,000 | 0.02 s | 27.74 s | 138.8 s / 1M rows | 4.9145 |
| V3 Cython | 200,000 | 0.01 s | 27.58 s | 137.9 s / 1M rows | 4.9031 |
| V4 Numba | 200,000 | 0.01 s | 27.79 s | 139.0 s / 1M rows | 4.9349 |
| V5 multiprocessing | 1,957,859 | 0.07 s | 199.70 s | 102.0 s / 1M rows | **4.6036** |
| V6 GPU CUDA | 1,957,859 | 0.04 s | 29.61 s | **15.1 s / 1M rows** | 4.6225 |

Key takeaway: multiprocessing on the larger 2M-row subset produced the best RMSE, while the GPU CUDA version had the best normalized throughput at about 15x faster than the pure Python baseline.

## How To Run Locally

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies.

```bash
pip install -r requirements.txt
```

3. Place the raw dataset locally.

```text
data/raw/train.csv
```

4. Run the ETL notebook.

```bash
jupyter notebook notebooks/01_pyspark_etl.ipynb
```

5. Run the ML optimization notebook.

```bash
jupyter notebook notebooks/02_ml_optimization.ipynb
```

6. Run the data quality validator against the CSV preview sample after ETL.

```bash
python -m src.data_quality.validator --input data/sample/clean_preview.csv
```

7. Run tests.

```bash
pytest tests/ -v
```

8. Optional Airflow demo.

```bash
airflow db init
airflow dags test nyc_taxi_pipeline 2024-01-01
```

## Project Structure

```text
nyc-taxi-de-pipeline/
|-- README.md
|-- requirements.txt
|-- configs/
|   `-- pipeline_config.yaml
|-- dags/
|   |-- __init__.py
|   `-- nyc_taxi_pipeline_dag.py
|-- docs/
|   `-- interview_notes.md
|-- notebooks/
|   |-- 01_pyspark_etl.ipynb
|   `-- 02_ml_optimization.ipynb
|-- src/
|   |-- __init__.py
|   |-- data_quality/
|   |   |-- __init__.py
|   |   |-- profiler.py
|   |   `-- validator.py
|   |-- etl/
|   |   |-- __init__.py
|   |   |-- cleaner.py
|   |   |-- features.py
|   |   `-- gold_aggregator.py
|   `-- ml/
|       |-- __init__.py
|       |-- fast_cython_dist.pyx
|       |-- model.py
|       `-- train.py
`-- tests/
    |-- __init__.py
    `-- test_cleaner.py
```

## Limitations And Honest Notes

- This is a local reproducible portfolio project, not a production deployment.
- The Airflow DAG is an orchestration demo and is intended for local testing with `airflow dags test`.
- The data quality task in the DAG validates the 10,000-row CSV preview sample, not every Silver Parquet row.
- Raw data, processed data, sample outputs, logs, caches, and environment files are intentionally ignored by Git.
- The project does not include real-time ingestion, streaming, managed cloud services, or additional infrastructure.
- The notebooks contain captured run outputs from the local experiment. Re-running them may produce small timing or RMSE differences depending on hardware and random initialization.
