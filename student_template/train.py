#!/usr/bin/env python3
"""python train.py --train data/train.parquet --out model/"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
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
        return {"pr_auc": 0.0, "roc_auc": 0.0}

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


def save_model(model, out: Path):
    # В Docker сам каталог model — точка монтирования. Соседние модели сохраняем.
    out.mkdir(parents=True, exist_ok=True)
    parts = ("metadata", "stages")
    if any((out / name).is_symlink() for name in parts):
        raise ValueError("Компоненты модели не должны быть ссылками")
    if any((out / name).exists() for name in parts):
        files = list((out / "metadata").glob("part-*"))
        if (len(files) != 1 or not (out / "stages").is_dir()
                or json.loads(files[0].read_text()).get("class") != "org.apache.spark.ml.PipelineModel"):
            raise ValueError("В --out уже есть данные другой модели")

    with TemporaryDirectory(dir=out) as tmp:
        new = Path(tmp) / "model"
        model.write().save(str(new))
        # При ошибке переименования возвращаем уже перемещённые части.
        with ExitStack() as undo:
            for name in parts:
                target = out / name
                if target.exists():
                    old = target.rename(Path(tmp) / name)
                    undo.callback(old.rename, target)
                (new / name).rename(target)
                undo.callback(target.rename, new / name)
            # Удаляем устаревшие копии метрик прежнего формата модели.
            if (Path(tmp) / "metadata").exists():
                for name in ("_metrics.json", "_run_id"):
                    if (out / name).is_file():
                        old = (out / name).rename(Path(tmp) / name)
                        undo.callback(old.rename, out / name)
            undo.pop_all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stage-log", type=Path, default=os.getenv("SPARK_STAGE_LOG"), help="новый CSV с завершёнными стадиями Spark UI")
    args = parser.parse_args()
    if args.stage_log and (args.stage_log.exists() or not args.stage_log.parent.is_dir()):
        parser.error("--stage-log должен указывать на новый файл в существующей папке")
    train_path = args.train.resolve()
    out_dir = args.out.resolve()
    metrics_path = Path(__file__).resolve().with_name("metrics.json")
    if train_path.is_relative_to(out_dir) or metrics_path.is_relative_to(out_dir):
        parser.error("--out не должен содержать train или metrics.json")
    metrics = train(train_path, out_dir, args.stage_log)
    payload = json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False)
    metrics_path.write_text(payload + "\n", encoding="utf-8")
    print("[train]", metrics["pipeline"], flush=True)


def train(train_path: Path, out_dir: Path, stage_log: Path | None):
    data_dir = train_path.parent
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
        print("[5/5] Оценка и сохранение метрик", flush=True)
        holdout = eval_on(spark, best, data_dir, "holdout")
        shifted = eval_on(spark, best, data_dir, "holdout_shifted")
        save_model(best, out_dir)
        print(f"[run] {spark.sparkContext.applicationId}", flush=True)
        tree = best.stages[-1]
        pipeline = {
            "n_partitions_used": int(spark.conf.get("spark.sql.shuffle.partitions")),
            "shuffle_write_bytes": last_shuffle_write(spark, stage_log),
            "cv_pr_auc_mean": float(max(cv_model.avgMetrics)),
            "cv_num_folds": cv.getNumFolds(),
            "final_maxDepth": tree.getMaxDepth(),
            "final_maxIter": tree.getMaxIter(),
        }
    finally:
        spark.stop()
    pipeline["runtime_seconds"] = round(time.perf_counter() - start, 1)
    return dict(data=data, holdout=holdout, shifted=shifted, pipeline=pipeline)


if __name__ == "__main__":
    main()
