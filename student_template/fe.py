#!/usr/bin/env python3
"""Общая предобработка для train.py и predict.py в Spark 4.0."""

from __future__ import annotations

from pyspark.sql import DataFrame, functions as F

LEAKY_COLUMNS = ("SupportInteractions", "AvgMonthlyCharge")
# Медиана по train.parquet, проверяется в notebooks/02_feature_engineering.ipynb.
TRAIN_MEDIAN_MONTHS = 31

# Годы с необязательными месяцами либо только месяцы (в том числе без единиц).
_TENURE = (
    r"^(?:(\d+)\s*(?:y|years?)(?:\s*(\d+)\s*(?:m|months?))?"
    r"|(\d+)\s*(?:m|months?)?)$"
)


def apply_fe(df: DataFrame) -> DataFrame:
    """Сохранить исходные поля для EDA, удалить утечки и добавить числа для ML."""
    label = F.lower(F.trim("TenureLabel"))

    def part(index: int):
        return F.regexp_extract(label, _TENURE, index).try_cast("int")

    years, remainder, months_only = part(1), part(2), part(3)
    parsed = F.coalesce(months_only, years * 12 + F.coalesce(remainder, F.lit(0)))

    fee = F.col("MonthlyFee")
    total = F.trim("TotalCharges").try_cast("double")
    # Реальный нулевой стаж сохраняем. Оцениваем только отсутствующий.
    inferred = F.when(fee > 0, F.round(F.try_divide(total, fee)).try_cast("int"))
    tenure = F.coalesce(parsed, inferred, F.lit(TRAIN_MEDIAN_MONTHS))

    return (
        df.drop(*LEAKY_COLUMNS)
        .withColumn("tenure_months", tenure)
        .withColumn("total_charges", F.coalesce(total, fee * F.col("tenure_months")))
    )
