#!/bin/bash
# Запуск из /workspace внутри контейнера. Исходные команды работают из одного каталога.
set -eu
work=$(mktemp -d)
cleanup() {
    for link in "$work"/*; do
        if [ -L "$link" ]; then unlink "$link"; fi
    done
    rmdir --ignore-fail-on-non-empty "$work"
}
trap cleanup EXIT
for path in student_template/train.py student_template/predict.py data model; do
    ln -s "/workspace/$path" "$work/"
done
ln -s /workspace/predictions/holdout.parquet "$work/preds.parquet"
ln -s /workspace/predictions/holdout_shifted.parquet "$work/preds_shifted.parquet"
cd "$work"
export PYTHONDONTWRITEBYTECODE=1
time python train.py --train data/train.parquet --out model/
python predict.py --model model/ --input data/holdout.parquet --out preds.parquet
python predict.py --model model/ --input data/holdout_shifted.parquet --out preds_shifted.parquet
