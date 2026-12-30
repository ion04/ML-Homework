"""Шесть пар измерений на прогретом кэше. Запуск из корня проекта."""
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fe import apply_fe


def missing(name):
    return F.col(name).isNull() | (F.trim(name) == "")


def separate(df):
    return (df.count(), df.filter(missing("TotalCharges")).count(),
            df.filter(missing("TenureLabel")).count(), df.agg(F.avg("Churn")).first()[0])


def merged(df):
    return tuple(df.agg(F.count("*"), F.count_if(missing("TotalCharges")),
                        F.count_if(missing("TenureLabel")), F.avg("Churn")).first())


def main():
    spark = SparkSession.builder.appName("eda-benchmark").getOrCreate()
    try:
        df = apply_fe(spark.read.parquet("data/train.parquet")).cache()
        expected = separate(df)
        assert merged(df) == expected
        print("warmup", expected, flush=True)
        timings = {separate: [], merged: []}
        for i in range(6):
            order = (separate, merged) if i % 2 == 0 else (merged, separate)
            for func in order:
                start = perf_counter()
                result = func(df)
                elapsed = perf_counter() - start
                assert result == expected
                timings[func].append(elapsed)
            print(f"pair {i+1} first={order[0].__name__} "
                  f"separate={timings[separate][-1]:.6f} merged={timings[merged][-1]:.6f}", flush=True)
        print(f"median separate={median(timings[separate]):.6f} "
              f"merged={median(timings[merged]):.6f}", flush=True)
        df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
