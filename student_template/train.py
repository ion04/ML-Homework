#!/usr/bin/env python3
"""python student_template/train.py --train data/train.parquet --out model/churn"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
from urllib.request import urlopen

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession, functions as F

from fe import LEAKY_COLUMNS, apply_fe

SEED = 42
FOLDS = 3
CATEGORIES = ["ContractType", "PaymentMethod", "Gender"]
NUMERIC = [
    "MonthlyFee", "HasInternetService", "HasPhoneService", "HasOnlineSecurity",
    "HasTechSupport", "StreamingTV", "StreamingMovies", "PaperlessBilling",
    "SeniorCitizen", "Partner", "Dependents", "MultipleLines", "OnlineBackup",
    "DeviceProtection", "Age", "tenure_months", "total_charges",
]


class BalancedPipeline(Pipeline):
    """Веса зависят только от обучающей части текущего вызова fit."""

    def _fit(self, dataset: DataFrame):
        rate = dataset.agg(F.avg("Churn")).first()[0]
        if rate is None or not 0 < rate < 1:
            raise ValueError("Для обучения нужны оба класса Churn")
        weight = F.when(F.col("Churn") == 1, 0.5 / rate).otherwise(0.5 / (1 - rate))
        # В сохранённый PipelineModel входят только стандартные стадии Spark.
        return super()._fit(dataset.withColumn("weight", weight))


def describe(df: DataFrame, holdout: DataFrame) -> dict:
    def empty(name):
        return F.col(name).isNull() | (F.trim(name) == "")

    stats = df.agg(
        F.count("*").alias("n"),
        F.count_if(empty("TotalCharges")).alias("missing"),
        F.count_if(empty("TenureLabel")).alias("empty"),
        F.avg("Churn").alias("rate"),
    ).first()
    top = df.groupBy("ContractType").count().orderBy(F.desc("count"), "ContractType").first()
    return {
        "n_train": stats.n,
        "n_holdout": holdout.count(),
        "n_missing_total_charges": stats.missing,
        "n_tenure_label_empty": stats.empty,
        "churn_rate": round(stats.rate, 4),
        "top_contract_category": top.ContractType,
        "top_contract_share": round(top["count"] / stats.n, 4),
        "leaky_columns_dropped": list(LEAKY_COLUMNS),
    }


def build_cv():
    indices = [name + "_idx" for name in CATEGORIES]
    encoded = [name + "_ohe" for name in CATEGORIES]
    indexer = StringIndexer(inputCols=CATEGORIES, outputCols=indices, handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=indices, outputCols=encoded, dropLast=False)
    assembler = VectorAssembler(inputCols=NUMERIC + encoded, outputCol="features")
    gbt = GBTClassifier(labelCol="Churn", weightCol="weight", seed=SEED,
                        stepSize=0.1, maxBins=32, subsamplingRate=1.0)
    pipeline = BalancedPipeline(stages=[indexer, encoder, assembler, gbt])
    grid = (ParamGridBuilder()
            .addGrid(gbt.maxDepth, [3, 4, 5])
            .addGrid(gbt.maxIter, [20, 40]).build())
    evaluator = BinaryClassificationEvaluator(
        labelCol="Churn", metricName="areaUnderPR", numBins=0
    )
    return CrossValidator(estimator=pipeline, estimatorParamMaps=grid, evaluator=evaluator,
                          foldCol="fold", numFolds=FOLDS, seed=SEED, parallelism=1)


def eval_on(spark, model, data_dir: Path, name: str) -> dict:
    """Сохраняем структуру метрик при отсутствии закрытой разметки."""
    labels_path = data_dir / f"{name}_labels.parquet"
    if not labels_path.exists():
        print(f"[eval] {name}: нет меток, метрики недоступны", flush=True)
        return {"pr_auc": None, "roc_auc": None}

    from sklearn.metrics import average_precision_score, roc_auc_score

    test = apply_fe(spark.read.parquet(str(data_dir / f"{name}.parquet")))
    labels = spark.read.parquet(str(labels_path)).select("id", "Churn")
    scores = model.transform(test).select("id", vector_to_array("probability")[1].alias("score"))
    pairs = scores.join(labels, "id", "full").toPandas()
    if pairs.isna().any().any() or not pairs.id.is_unique or pairs.Churn.nunique() != 2:
        raise ValueError(f"{name}: проверьте соответствие id и метки классов")
    return {
        "pr_auc": float(average_precision_score(pairs.Churn, pairs.score)),
        "roc_auc": float(roc_auc_score(pairs.Churn, pairs.score)),
    }


def completion_key(stage):
    # Spark UI 4.0 выдаёт временные метки UTC с суффиксом GMT.
    completed = datetime.fromisoformat(stage["completionTime"].replace("GMT", "+00:00"))
    return completed, stage["stageId"], stage["attemptId"]


def last_shuffle_write(spark, stage_log=None):
    """Последняя завершённая стадия приложения, включая стадию с нулевой записью."""
    sc = spark.sparkContext
    if not sc.uiWebUrl:
        return None
    port = urlsplit(sc.uiWebUrl).port
    api = f"http://127.0.0.1:{port}/api/v1/applications/{sc.applicationId}/stages"
    try:
        with urlopen(api + "?status=complete&details=false", timeout=10) as response:
            stages = json.load(response)
        completed = [s for s in stages if s.get("completionTime")]
        last = max(completed, key=completion_key)
    except (OSError, ValueError, KeyError) as error:
        print(f"[ui] не удалось прочитать Spark UI: {error}")
        return None

    if stage_log is not None:
        fields = ["stageId", "attemptId", "submissionTime", "completionTime",
                  "shuffleWriteBytes", "name"]
        with stage_log.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(completed, key=completion_key))
    print(f"[ui] app={sc.applicationId} completed={len(completed)} "
          f"stage={last['stageId']} completionTime={last['completionTime']} "
          f"shuffleWriteBytes={last['shuffleWriteBytes']}")
    return last["shuffleWriteBytes"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage-log", type=Path, help="новый CSV с завершёнными стадиями Spark UI")
    args = parser.parse_args()
    if args.stage_log and (args.stage_log.exists() or not args.stage_log.parent.is_dir()):
        parser.error("--stage-log должен указывать на новый файл в существующей папке")
    train_path = args.train.resolve()
    data_dir = train_path.parent
    out_dir = args.out.resolve()
    metrics_path = Path(__file__).with_name("metrics.json")
    if out_dir.exists() and any(out_dir.iterdir()) and not (out_dir / "metadata").is_dir():
        parser.error("--out должен указывать на каталог модели или пустую папку")

    start = time.perf_counter()
    spark = (SparkSession.builder.appName("churn-train")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    try:
        print("[1/5] Загрузка и apply_fe", spark.sparkContext.uiWebUrl, flush=True)
        df = apply_fe(spark.read.parquet(str(train_path))).cache()
        print("[2/5] EDA", flush=True)
        data = describe(df, spark.read.parquet(str(data_dir / "holdout.parquet")))
        print(data, flush=True)

        print("[3/5] Подготовка фолдов", flush=True)
        folded = (df.select("id", "Churn", *NUMERIC, *CATEGORIES)
                  .withColumn("fold", F.pmod(F.xxhash64("id", F.lit(SEED)), F.lit(FOLDS)).cast("int"))
                  .repartition(4, "id").drop("id").cache())
        folded.count()  # Материализуем узкую таблицу до освобождения исходного кэша.
        df.unpersist()
        cv = build_cv()
        print("[4/5] CrossValidator.fit", flush=True)
        fit_start = time.perf_counter()
        cv_model = cv.fit(folded)
        print(f"[cv] fit_seconds={time.perf_counter()-fit_start:.2f}", flush=True)
        folded.unpersist()
        for params, mean, std in zip(cv.getEstimatorParamMaps(), cv_model.avgMetrics, cv_model.stdMetrics):
            values = {p.name: v for p, v in params.items()}
            print(f"[cv] {values} PR-AUC={mean:.8f} std={std:.8f}", flush=True)

        best = cv_model.bestModel
        best.write().overwrite().save(str(out_dir))
        print("[5/5] Оценка и сохранение метрик", flush=True)
        holdout = eval_on(spark, best, data_dir, "holdout")
        shifted = eval_on(spark, best, data_dir, "holdout_shifted")
        tree = best.stages[-1]
        pipeline = {
            "n_partitions_used": int(spark.conf.get("spark.sql.shuffle.partitions")),
            "shuffle_write_bytes": last_shuffle_write(spark, args.stage_log),
            "cv_pr_auc_mean": float(max(cv_model.avgMetrics)),
            "cv_num_folds": cv.getNumFolds(),
            "final_maxDepth": tree.getMaxDepth(),
            "final_maxIter": tree.getMaxIter(),
        }
    finally:
        spark.stop()
    pipeline["runtime_seconds"] = round(time.perf_counter() - start, 1)
    metrics = dict(data=data, holdout=holdout, shifted=shifted, pipeline=pipeline)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    print("[train]", pipeline, flush=True)


if __name__ == "__main__":
    main()
