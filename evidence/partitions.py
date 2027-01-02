"""Время fit при разном числе разделов обучающей таблицы."""
import sys
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession

sys.path.insert(0, str(Path("student_template").resolve()))
from fe import apply_fe
from train import build_cv, NUMERIC, CATEGORIES


def measure(df, n, iterations):
    part = df.repartition(n, "id").drop("id").cache()
    try:
        assert part.count() == 100000 and part.rdd.getNumPartitions() == n
        pipeline = build_cv().getEstimator()
        pipeline.getStages()[-1].setMaxDepth(3).setMaxIter(iterations)
        start = perf_counter()
        model = pipeline.fit(part)
        elapsed = perf_counter() - start
        assert model.stages[-1].getNumTrees == iterations
        print(f"partitions={n} iterations={iterations} fit_seconds={elapsed:.3f}", flush=True)
        return elapsed
    finally:
        part.unpersist(blocking=True)


if __name__ == "__main__":
    spark = SparkSession.builder.appName("partition-test").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        spark.conf.set("spark.sql.shuffle.partitions", "8")
        print(f"Spark {spark.version}, {spark.sparkContext.master}, SQL shuffle=8, depth=3")
        df = apply_fe(spark.read.parquet("data/train.parquet")).select(
            "id", "Churn", *NUMERIC, *CATEGORIES)
        measure(df, 4, 3)  # Прогрев
        times = {n: [] for n in (2, 4, 8, 200)}
        for order in [(4, 200, 2, 8), (8, 2, 200, 4)]:
            for n in order:
                times[n].append(measure(df, n, 30))
        for n, values in times.items():
            print(f"partitions={n} mean_seconds={sum(values)/len(values):.3f}")
    finally:
        spark.stop()
