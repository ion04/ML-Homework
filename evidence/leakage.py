"""Сравнение четырёх GBT на одном внутреннем разбиении, без сохранения моделей."""
import sys
from pathlib import Path

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path("student_template").resolve()))
from fe import apply_fe
from train import build_cv


def main():
    spark = SparkSession.builder.appName("churn-leakage-study").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        # Только для эксперимента сохраняем копии двух удаляемых полей.
        raw = spark.read.parquet("data/train.parquet")
        support = "support_present"
        charge = "avg_charge"
        raw = (raw.withColumn(support, F.col("SupportInteractions").isNotNull().cast("int"))
               .withColumn(charge, F.col("AvgMonthlyCharge")))
        data = (apply_fe(raw)
                .withColumn("validation", F.pmod(F.xxhash64("id", F.lit(2026)), F.lit(5)) == 0)
                .repartition(4, "id").cache())
        fit = data.filter(~F.col("validation"))
        valid = data.filter("validation")
        for name, part in [("train", fit), ("validation", valid)]:
            n, pos = part.agg(F.count("*"), F.sum("Churn")).first()
            print(f"{name}: n={n}, positives={pos}, rate={pos/n:.6f}", flush=True)

        pr = BinaryClassificationEvaluator(labelCol="Churn", metricName="areaUnderPR", numBins=0)
        roc = BinaryClassificationEvaluator(labelCol="Churn", metricName="areaUnderROC", numBins=0)
        for label, extra in [("clean", []), ("support", [support]), ("charge", [charge]),
                             ("both", [support, charge])]:
            pipeline = build_cv().getEstimator()
            assembler, gbt = pipeline.getStages()[-2:]
            base = assembler.getInputCols()
            assert not set(base).intersection([support, charge, "id", "validation", "Churn"])
            assembler.setInputCols(base + extra)
            gbt.setMaxDepth(3).setMaxIter(40)
            model = pipeline.fit(fit)
            scores = model.transform(valid).select("Churn", "rawPrediction").cache()
            try:
                print(f"{label}: width={model.stages[-1].numFeatures}, "
                      f"PR-AUC={pr.evaluate(scores):.8f}, ROC-AUC={roc.evaluate(scores):.8f}",
                      flush=True)
            finally:
                scores.unpersist()
        data.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
