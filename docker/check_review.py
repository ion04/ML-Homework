"""Проверка путей, сортировки стадий и сохранения модели без запуска Spark."""
import io
import json
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, "/workspace/student_template")
import predict
import train


def check_paths():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        source = root / "data" / "in.parquet"
        model = root / "model" / "churn"
        for path in (source, model):
            path.mkdir(parents=True)
            (path / "marker").write_text("unchanged")
        alias = root / "alias"
        alias.symlink_to(model, target_is_directory=True)
        invalid = [model, source, model.parent, source.parent, model / "child",
                   source / "child", alias, alias / "child", model / ".." / "churn",
                   root]
        for dest in invalid:
            args = ["predict.py", "--model", str(model), "--input", str(source), "--out", str(dest)]
            with patch.object(sys, "argv", args), patch.object(predict, "SparkSession") as spark:
                with redirect_stderr(io.StringIO()) as err:
                    try:
                        predict.main()
                    except SystemExit as exc:
                        assert exc.code == 2 and "--out пересекается" in err.getvalue()
                    else:
                        raise AssertionError(dest)
                spark.builder.appName.assert_not_called()
            assert all((p / "marker").read_text() == "unchanged" for p in (source, model))
        print(f"OK: {len(invalid)} unsafe destinations rejected")


def check_stages():
    def stage(number, attempt, sec, size):
        return dict(stageId=number, attemptId=attempt, shuffleWriteBytes=size,
                    completionTime=f"2026-12-30T12:31:{sec:02}.000GMT")

    spark = SimpleNamespace(sparkContext=SimpleNamespace(
        uiWebUrl="http://localhost:4040", applicationId="test"))
    stages = [stage(8, 0, 10, 5), stage(3, 0, 11, 1),
              stage(4, 1, 11, 9), stage(4, 0, 11, 7)]
    cases = [(stages[:2], 1), (stages, 9), (stages[::-1], 9),
             ([stage(1, 0, 2, 0)], 0)]
    for sample, expected in cases:
        with patch.object(train, "urlopen", return_value=io.BytesIO(json.dumps(sample).encode())):
            assert train.last_shuffle_write(spark) == expected
    print(f"OK: {len(cases)} stage ordering checks")


def check_save():
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        sibling = out / "churn"
        sibling.mkdir()

        def save(path):
            root = Path(path)
            (root / "metadata").mkdir(parents=True)
            (root / "metadata/part-0").write_text('{"class":"org.apache.spark.ml.PipelineModel"}')
            (root / "stages").mkdir()

        model = SimpleNamespace(write=lambda: SimpleNamespace(save=save))
        train.save_model(model, out)
        (out / "stages/old").touch()
        train.save_model(model, out)
        assert sibling.is_dir() and (out / "metadata/part-0").exists()
        assert (out / "stages").is_dir() and not (out / "stages/old").exists()
        print("OK: model saved twice, sibling directory preserved")


if __name__ == "__main__":
    check_paths()
    check_stages()
    check_save()
