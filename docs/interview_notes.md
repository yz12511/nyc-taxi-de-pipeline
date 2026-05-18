# 面试说明书 — NYC Taxi DE Pipeline

> 适用岗位：数据开发 / 数据工程实习
> 对应简历条目见底部

---

## 一句话介绍

用 PySpark 处理 **5542 万行** NYC 出租车数据，构建 Bronze→Silver→Gold 数仓分层，设计 Airflow 调度 DAG（orchestration demo），并对比六种计算优化策略，GPU 端到端吞吐比纯 Python **快 15 倍**，最优 RMSE **4.6036**。

---

## 核心数字（必背）

| 问什么 | 答什么 |
|--------|--------|
| 原始行数 | **55,423,856 行** |
| 清洗后行数 | **53,163,792 行** |
| 保留率 | **95.9%** |
| Stage 1 后 | 54,010,932 行 |
| Stage 3 后 | 53,448,683 行 |
| ETL 环境 | PySpark local[\*]，Driver/Executor 各 **4 GB** |
| ML 子集 | 读入 200 万，有效 **195.8 万行** |
| 最优 RMSE | **4.6036**（V5 多进程 + 2M 数据） |
| GPU 效率 | **15.1 s/1M 行**（V6）vs **228.3 s/1M 行**（V1） |
| 加速比 | 端到端约 **15×**；特征提取单步约 **800~1600×** |
| 模型参数 | **2,107,393**（4 层 MLP，1024 神经元/层） |

---

## 六版本 RMSE 真实数字

| 版本 | 数据量 | RMSE (Epoch 5) | 效率 (s/1M行) |
|------|--------|---------------|-------------|
| V1 纯Python | 200k | 4.9340 | 228.3 |
| V2 NumPy | 200k | 4.9145 | 138.8 |
| V3 Cython | 200k | **4.9031** | 137.9 |
| V4 Numba JIT | 200k | 4.9349 | 139.0 |
| V5 多进程 | 2M | **4.6036** ✓ | 102.0 |
| V6 GPU CUDA | 2M | 4.6225 | **15.1** ✓ |

> 来源：02_ml_optimization.ipynb 真实运行 Epoch 5 输出，非估算。

---

## 高频问题

### Q: 你的 ETL 做了什么？

> 分四阶段。第一阶段删空值去重，过票价（2.5-500 美元）、乘客数（1-6 人）和 NYC 地理边界框，降到 5401 万行。第二阶段用 PySpark SQL Functions 实现 Haversine 公式计算球面距离，不用 UDF，避免 JVM 到 Python 的序列化开销。第三阶段距离过滤，排除极短高价和极长低价两类噪声，降到 5344 万行。第四阶段引入 fare_per_km 派生字段做最终过滤，同时提取 pickup_year 和 pickup_month 两列，最终 5316 万行，输出 partitionBy(year, month) 的 Parquet。

### Q: 为什么 Parquet 要按 year/month 分区？

> NYC taxi 数据横跨 2009-2015 年，下游如果只查某一个月，Parquet partition pruning 可以直接跳过其他月份的文件，不用全量扫描。分区后按月查询 IO 大幅减少。另外 partitionBy 的列也直接作为特征工程的来源，不需要在建模时再从字符串 datetime 重新解析。

### Q: 为什么主输出用 Parquet 而不是 CSV？

> Parquet 是列式存储，下游分析只选部分列时 IO 低得多；压缩率也比 CSV 高 3-5 倍。CSV 只保留了 10,000 行的预览样本，供快速 review 用。coalesce(1) 只对这个小样本用，不会对 5316 万行全量数据做单文件合并，因为那会让本地批处理非常低效。

### Q: 你说的 Bronze/Silver/Gold 具体是什么？

> Bronze 是原始 CSV，不做任何修改。Silver 是 4 阶段清洗后的 Parquet，partitioned by year/month。Gold 有两张表：一张是 monthly_fare_summary，按 (year, month) 聚合了 trip_count、avg_fare、p50、p99 等业务指标，供 BI 报表用；另一张是 ml_features，直接存储 6 维特征宽表，ML pipeline 可以直接读取，不需要重复做特征工程。

### Q: Airflow DAG 怎么设计的？

> 四个 task 串行：ETL → 数据质量校验 → Gold 聚合 → 通知。本地 demo 中 data_quality task 校验 Silver 预览样本，失败会抛异常阻断 Gold 写入，Silver 行数通过 XCom 传给下游。需要说明的是，这个 repo 是本地可复现 portfolio 版本，DAG 用 PythonOperator 包装 Spark session 来展示 orchestration flow；这里没有实现长期 Airflow 调度或完整 Silver Parquet 质量校验。

### Q: 六个 ML 版本有什么区别？

> V1 纯 Python 循环，200k 行特征提取 16 秒，是基线。V2 NumPy 向量化，0.02 秒，快 800 倍，RMSE 4.9145。V3 Cython 预编译距离函数，0.01 秒，RMSE 4.9031，是 200k 版本里最好的。V4 Numba JIT 也是 0.01 秒，但 RMSE 4.9349 比 V3 略差，说明 JIT 和 Cython 的编译结果有细微差异。V5 扩展到全量 2M 数据加多进程，RMSE 降到 4.6036，验证了更大数据对精度的提升比优化计算更有价值。V6 GPU 端到端效率 15.1 s/1M 行，是最快的，RMSE 4.6225 略高于 V5。

### Q: 为什么 V3 的 RMSE 比 V2 还低，但 V4 又比 V3 高？

> 这三个版本都是 200k 数据、同样的模型结构，差异来自随机初始化和 shuffle 的随机性，不是系统性差异。三者 RMSE 都在 4.90-4.93 区间，说明特征提取方式（NumPy/Cython/Numba）对精度基本没有影响，主要影响的是速度。

### Q: 数据质量模块做了什么？

> 封装成 validator.py，命令行调用，退出码 0=通过，1=有告警。四项检查：各字段空值率（>0.1% 告警）、范围越界（和 ETL 规则对齐）、fare_per_km 极端值、均值/标准差/分位数分布统计。还有 profiler.py 做漂移检测，对比当前批次和历史基线的均值差异，超过 20% 告警。

### Q: 单元测试写了什么？

> pytest，测了三个方向：空值校验（注入 20% 空值验证告警触发）、范围校验（负票价/零乘客/超出 NYC bbox），特征工程（shape 和 dtype 验证，标准化均值/方差验证）。还有几个用真实数字写的数量级断言，比如断言保留率在 90%-99% 之间，最优 RMSE 在 3-8 之间，防止 pipeline 大范围返回异常结果。

---

## 简历条目（推荐写法）

```
NYC Taxi Fare Data Engineering Pipeline
· Built a PySpark ETL pipeline for 55.4M NYC taxi records, applying null,
  duplicate, fare, passenger, geographic, distance, and fare-per-km filters;
  retained 53.2M rows (95.9% retention rate).
· Refactored the cleaning workflow into reusable ETL modules; output partitioned
  Parquet by pickup year/month to support downstream time-based partition pruning,
  and generated Gold-layer aggregations (monthly fare summary + ML feature table).
· Added a data quality validation layer (null-rate, range, fare-per-km checks)
  and used it as a quality gate in the Airflow orchestration demo.
· Compared Python, NumPy, Cython, Numba, multiprocessing, and CUDA implementations
  for feature extraction and MLP training; reduced normalized runtime from 228.3s
  to 15.1s per 1M rows; best RMSE of 4.6036 achieved with multiprocessing on 2M rows.
```
