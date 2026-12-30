"""Проверка путей, сортировки стадий и отката модели без запуска Spark."""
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
                   source.as_uri(), root]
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


def check_publication():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        model, metrics = root / "model", root / "metrics.json"
        legacy = model / "churn"
        legacy.mkdir(parents=True)
        (legacy / "keep").write_text("unchanged")
        staged = model / "candidate"

        def prepare(run):
            (staged / "metadata").mkdir(parents=True)
            (staged / "metadata/part-0").write_text('{"class":"org.apache.spark.ml.PipelineModel"}')
            (staged / "stages").mkdir()
            (staged / "stages/marker").write_text(run)
            (staged / "_run_id").write_text(run)

        prepare("first")
        train.publish(staged, model, metrics, {"pipeline": {"final_maxDepth": 3}})
        previous = metrics.read_bytes()
        assert previous == (model / "_metrics.json").read_bytes()
        assert (model / "_run_id").read_text() == "first"

        prepare("second")
        candidate = {"pipeline": {"final_maxDepth": 4}}
        with patch.object(Path, "replace", side_effect=OSError("simulated write error")):
            try:
                train.publish(staged, model, metrics, candidate)
            except OSError as error:
                assert str(error) == "simulated write error"
            else:
                raise AssertionError("Expected publication failure")
        assert (model / "stages/marker").read_text() == "first"
        assert (model / "_run_id").read_text() == "first"
        assert previous == metrics.read_bytes() == (model / "_metrics.json").read_bytes()

        train.publish(staged, model, metrics, candidate)
        assert (model / "stages/marker").read_text() == "second"
        assert (model / "_run_id").read_text() == "second"
        assert json.loads(metrics.read_text()) == candidate
        assert metrics.read_bytes() == (model / "_metrics.json").read_bytes()
        assert (legacy / "keep").read_text() == "unchanged"
        assert not (model / ".previous").exists()
        print("OK: initial publication, rollback, retry and preservation of sibling files")


if __name__ == "__main__":
    check_paths()
    check_stages()
    check_publication()
