"""Четыре GBT на одном разбиении train, проверка сдвига и прогнозы без меток."""
import sys
from pathlib import Path

import numpy as np
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path("student_template").resolve()))
from fe import apply_fe
from train import build_cv


def features(raw):
    # Только в эксперименте сохраняем копии удаляемых полей.
    return apply_fe(raw.withColumn("support_present", F.col("SupportInteractions").isNotNull().cast("int"))
                    .withColumn("avg_charge", F.col("AvgMonthlyCharge")))


def simulate(valid, shifted):
    # Выбор строк не зависит от Churn. Исходные id и метки остаются в Spark.
    rng = np.random.default_rng(42)
    v = valid.select("id", "ContractType", "PaymentMethod", "TenureLabel", "tenure_months",
                     "MonthlyFee").orderBy("id").toPandas()
    s = shifted.select("id", "ContractType", "PaymentMethod", "TenureLabel", "MonthlyFee",
                       "avg_charge", "support_present").orderBy("id").toPandas()
    n = len(v)
    # Переносим доли пропусков и новых форматов, сохраняя значение стажа.
    labels = v.TenureLabel.copy()
    order = rng.permutation(n)
    missing = round(n * (s.TenureLabel == "").mean())
    long_form = round(n * s.TenureLabel.str.contains("month|year").mean())
    bare = round(n * s.TenureLabel.str.isdigit().mean())
    labels.iloc[order[:missing]] = ""
    for i in order[missing:missing + long_form]:
        y, m = divmod(int(v.tenure_months[i]), 12)
        labels.iloc[i] = f"{y} years {m} months" if y else f"{m} months"
    for i in order[missing + long_form:missing + long_form + bare]:
        labels.iloc[i] = str(int(v.tenure_months[i]))

    payments = v.PaymentMethod.copy()
    novel = s.loc[~s.PaymentMethod.isin(v.PaymentMethod), "PaymentMethod"]
    order = rng.permutation(n)
    start = 0
    for method, count in novel.value_counts().items():
        end = start + round(n * count / len(s))
        payments.iloc[order[start:end]] = method
        start = end

    # Доли договоров меняем весами при оценке, не меняя договор отдельного клиента.
    target = s.ContractType.value_counts(normalize=True)
    weights = v.ContractType.map(target / v.ContractType.value_counts(normalize=True))
    assert np.isclose(weights.sum(), n)
    # Разрываем связь утечек с Churn, сохраняя совместное распределение
    # индикатора и отношения платежей из shifted.
    donors = s.iloc[rng.integers(len(s), size=n)]
    changes = v[["id"]].copy()
    changes["TenureLabel"] = labels
    changes["PaymentMethod"] = payments
    changes["support_present"] = donors.support_present.to_numpy()
    changes["avg_charge"] = v.MonthlyFee * (donors.avg_charge / donors.MonthlyFee).to_numpy()
    changes["mix"] = weights
    assert not changes.isna().any().any()
    print(f"simulation seed=42 n={n} empty={missing} long={long_form} bare={bare} new_payments={start}")
    base = valid.drop("TenureLabel", "PaymentMethod", "support_present", "avg_charge",
                      "total_charges", "tenure_months")
    changed = apply_fe(base.join(valid.sparkSession.createDataFrame(changes), "id")).cache()
    assert changed.count() == n
    assert not changed.select("id", "Churn").exceptAll(valid.select("id", "Churn")).take(1)
    return changed


def quality(model, data, weight=None):
    cols = ["Churn", "rawPrediction"] + ([weight] if weight else [])
    scores = model.transform(data).select(*cols).cache()
    try:
        evaluator = BinaryClassificationEvaluator(labelCol="Churn", numBins=0)
        if weight:
            evaluator.setWeightCol(weight)
        return tuple(evaluator.setMetricName(metric).evaluate(scores)
                     for metric in ("areaUnderPR", "areaUnderROC"))
    finally:
        scores.unpersist()


def compare(model, data, reference, name):
    frame = model.transform(data).select("id", "prediction",
        vector_to_array("probability")[1].alias("p")).toPandas().set_index("id", verify_integrity=True).sort_index()
    assert len(frame) == data.count() and frame.p.between(0, 1).all()
    if reference is None:
        reference = frame
    assert frame.index.equals(reference.index)
    rho = frame.p.corr(reference.p, method="spearman") if frame.p.nunique() > 1 else float("nan")
    changed = (frame.prediction != reference.prediction).mean()
    print(f"  {name} n={len(frame)} positive={frame.prediction.mean():.6f} mean_p={frame.p.mean():.6f} "
          f"changed={changed:.6f} spearman={rho:.6f}")
    return reference


def main():
    spark = SparkSession.builder.appName("churn-leakage-study").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        data = (features(spark.read.parquet("data/train.parquet"))
                .withColumn("validation", F.pmod(F.xxhash64("id", F.lit(2026)), F.lit(5)) == 0)
                .repartition(4, "id").cache())
        fit = data.filter(~F.col("validation"))
        valid = data.filter("validation")
        for name, part in [("train", fit), ("validation", valid)]:
            n, pos = part.agg(F.count("*"), F.sum("Churn")).first()
            print(f"{name}: n={n}, positives={pos}, rate={pos/n:.6f}", flush=True)

        tests = {name: features(spark.read.parquet(f"data/{name}.parquet")).cache()
                 for name in ("holdout", "holdout_shifted")}
        shifted = simulate(valid, tests["holdout_shifted"])
        print("weighted churn=%.6f" % shifted.selectExpr("sum(Churn * mix) / sum(mix)").first()[0])
        refs = {}
        for label, extra in [("clean", []), ("support", ["support_present"]),
                             ("charge", ["avg_charge"]), ("both", ["support_present", "avg_charge"])]:
            pipeline = build_cv().getEstimator()
            assembler, gbt = pipeline.getStages()[-2:]
            base = assembler.getInputCols()
            assert not set(base).intersection(["support_present", "avg_charge", "id", "validation", "Churn"])
            assembler.setInputCols(base + extra)
            gbt.setMaxDepth(3).setMaxIter(40)
            model = pipeline.fit(fit)
            pr, roc = quality(model, valid)
            print(f"{label}: width={model.stages[-1].numFeatures}, PR-AUC={pr:.8f}, ROC-AUC={roc:.8f}")
            for weight in (None, "mix"):
                p, r = quality(model, shifted, weight)
                print(f"  simulated weight={weight} PR-AUC={p:.8f} ROC-AUC={r:.8f} "
                      f"gap_pr={pr-p:.8f} gap_roc={roc-r:.8f}")
            for name, test in tests.items():
                refs[name] = compare(model, test, refs.get(name), name)
        for df in [data, shifted, *tests.values()]:
            df.unpersist()
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
