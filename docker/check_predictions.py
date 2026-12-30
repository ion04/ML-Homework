"""Проверка результатов predict.py из корня проекта в контейнере Spark."""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.ml import PipelineModel
from pyspark.sql import SparkSession

sys.path.insert(0, "/workspace/student_template")
from fe import apply_fe

EXPECTED = pa.schema([("id", pa.int32()), ("prediction", pa.int32()), ("probability", pa.float64())])


def check(spark, model, name, size):
    source = Path("data") / f"{name}.parquet"
    dest = Path("predictions") / source.name
    assert (dest / "_SUCCESS").is_file(), f"{name}: нет маркера завершения Spark"
    table = pq.read_table(dest)
    assert table.schema.equals(EXPECTED), table.schema
    assert all(col.null_count == 0 for col in table.columns)
    saved = table.to_pandas().set_index("id", verify_integrity=True).sort_index()
    ids = pq.read_table(source, columns=["id"])["id"].to_numpy()
    assert len(saved) == len(ids) == size
    np.testing.assert_array_equal(saved.index.to_numpy(), np.sort(ids))
    assert saved.prediction.isin([0, 1]).all()
    assert saved.probability.between(0, 1).all()
    np.testing.assert_array_equal(saved.prediction, saved.probability > 0.5)

    # Независимо читаем DenseVector из MLlib без преобразования vector_to_array.
    raw = spark.read.parquet(str(source))
    scored = model.transform(apply_fe(raw)).select("id", "prediction", "probability")
    rows = scored.orderBy("id").collect()
    np.testing.assert_array_equal(saved.index, [r.id for r in rows])
    np.testing.assert_array_equal(saved.prediction, [r.prediction for r in rows])
    np.testing.assert_array_equal(saved.probability, [r.probability[1] for r in rows])
    print(f"{name}: OK, n={size}, positive={saved.prediction.sum()}, "
          f"p=[{saved.probability.min():.6f}, {saved.probability.max():.6f}]", flush=True)


if __name__ == "__main__":
    spark = SparkSession.builder.appName("check-predictions").getOrCreate()
    try:
        metrics = Path("student_template/metrics.json").read_bytes()
        assert metrics == Path("model/_metrics.json").read_bytes(), "Несовпадение запусков"
        print("Verified run_id:", Path("model/_run_id").read_text().strip(), flush=True)
        model = PipelineModel.load("model")
        check(spark, model, "holdout", 20000)
        check(spark, model, "holdout_shifted", 15000)
    finally:
        spark.stop()
