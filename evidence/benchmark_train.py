"""Два полных запуска train.py в отдельных временных каталогах контейнера."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from pyspark import __version__ as spark_version


def baseline(source):
    """Разделяем агрегации и отключаем два явных кэша, сохраняя разбиение."""
    start = source.index("    stats = df.agg(")
    end = source.index("    top = df.groupBy", start)
    separate = '''    from types import SimpleNamespace
    stats = SimpleNamespace(
        n=df.count(),
        missing=df.filter(empty("TotalCharges")).count(),
        empty=df.filter(empty("TenureLabel")).count(),
        rate=df.agg(F.avg("Churn")).first()[0],
    )
'''
    source = source[:start] + separate + source[end:]
    if source.count(".cache()") != 2 or source.count(".unpersist()") != 2:
        raise ValueError("Проверьте изменения кэширования в train.py")
    source = source.replace(".cache()", "")
    return "".join(line for line in source.splitlines(keepends=True)
                   if not line.strip().startswith(("folded.count()", "df.unpersist()", "folded.unpersist()")))


def run(name, source):
    env = dict(os.environ, PYSPARK_SUBMIT_ARGS=(
        "--master local[4] --driver-memory 4g --conf spark.sql.shuffle.partitions=8 "
        "--conf spark.ui.retainedStages=10000 --conf spark.ui.showConsoleProgress=false pyspark-shell"))
    env.pop("SPARK_STAGE_LOG", None)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        (root / "train.py").write_text(source, encoding="utf-8")
        shutil.copyfile("student_template/fe.py", root / "fe.py")
        (root / "data").symlink_to(Path("data").resolve())
        print(f"\n{name}: {env['PYSPARK_SUBMIT_ARGS']}", flush=True)
        start = time.perf_counter()
        subprocess.run([sys.executable, "train.py", "--train", "data/train.parquet", "--out", "model/"],
                       cwd=root, env=env, check=True)
        elapsed = time.perf_counter() - start
        print(f"{name}: wall_seconds={elapsed:.3f}", flush=True)
        metrics = (root / "metrics.json").read_bytes()
        assert metrics == (root / "model/_metrics.json").read_bytes()
        assert (root / "model/stages").is_dir()
        result = json.loads(metrics)
        for key in ("runtime_seconds", "shuffle_write_bytes"):
            del result["pipeline"][key]
        return result


if __name__ == "__main__":
    print(f"Spark {spark_version}, Python {sys.version.split()[0]}", flush=True)
    source = Path("student_template/train.py").read_text(encoding="utf-8")
    before = run("baseline", baseline(source))
    after = run("optimized", source)
    # При распределённом суммировании могут отличаться последние биты float.
    means = [result["pipeline"].pop("cv_pr_auc_mean") for result in (before, after)]
    assert math.isclose(*means, rel_tol=0, abs_tol=1e-12), means
    assert before == after, (before, after)
    print("OK: data, evaluation, CV mean and selected parameters match")
