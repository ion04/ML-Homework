#!/usr/bin/env python3
"""Прогноз оттока с сохранённой PipelineModel.

python student_template/predict.py --model model/churn \
    --input data/holdout.parquet --out predictions/holdout.parquet
"""
import argparse
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import url2pathname

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Observation, SparkSession, functions as F

from fe import apply_fe


def local_path(value: str) -> Path:
    """Привести локальный путь или file URI к пути без ссылок и .."""
    if not value.strip():
        raise argparse.ArgumentTypeError("Пустой путь")
    uri = urlsplit(value)
    if uri.scheme == "file":
        if uri.netloc not in ("", "localhost") or not uri.path:
            raise argparse.ArgumentTypeError("Ожидается локальный file URI")
        value = url2pathname(uri.path)
    elif uri.scheme and not Path(value).drive:
        raise argparse.ArgumentTypeError("Поддерживаются только локальные пути")
    return Path(value).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Прогноз Churn без переобучения")
    parser.add_argument("--model", required=True, type=local_path, help="каталог PipelineModel")
    parser.add_argument("--input", required=True, type=local_path, help="исходные данные Parquet")
    parser.add_argument("--out", required=True, type=local_path, help="каталог Parquet для прогнозов")
    args = parser.parse_args()

    # overwrite удаляет каталог целиком. Запрещаем вложенность в обе стороны.
    for flag, source in (("--input", args.input), ("--model", args.model)):
        if args.out.is_relative_to(source) or source.is_relative_to(args.out):
            parser.error(f"--out пересекается с {flag}: {source}")

    spark = SparkSession.builder.appName("churn-predict").getOrCreate()
    try:
        model = PipelineModel.load(str(args.model))
        features = apply_fe(spark.read.parquet(str(args.input)))
        # Вектор GBT содержит [P(Churn=0), P(Churn=1)].
        predictions = model.transform(features).select(
            F.col("id").cast("int").alias("id"),
            F.col("prediction").cast("int").alias("prediction"),
            vector_to_array("probability")[1].alias("probability"),
        )
        # Счётчик вычисляется при записи, без повторного запуска модели.
        stats = Observation("predictions")
        output = predictions.observe(stats, F.count("*").alias("rows"))
        output.write.mode("overwrite").parquet(str(args.out))
        print(f"[predict] model={args.model} input={args.input} "
              f"out={args.out} rows={stats.get['rows']}", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
