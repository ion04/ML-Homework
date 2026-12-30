# Прогноз оттока клиентов

Учебный проект по бинарной классификации на PySpark 4.0.1. Модель GBT оценивает вероятность ухода клиента. Лучшая средняя PR-AUC на трёх фолдах обучающей выборки составила 0,523844.

## Структура

- [student_template](student_template/) — подготовка признаков, обучение и прогнозирование.
- [Отчёт](student_template/report.md) и [метрики](student_template/metrics.json) — результаты экспериментов и [замеры Spark](student_template/evidence/).
- [Тетрадки](notebooks/) — [анализ утечек](notebooks/01_eda_leakage.ipynb), [проверка признаков](notebooks/02_feature_engineering.ipynb) и [сравнение кодировщиков](notebooks/03_encoding_comparison.ipynb).
- [docker](docker/) — окружение и проверки.

## Запуск

Нужны Docker и Docker Compose v2. Образ содержит Python 3.11, Java 17 и [зависимости Python](docker/requirements.txt). Команды выполняются из корня проекта.

```bash
mkdir -p data model predictions
```

Поместите в `data/` три файла задания — `train.parquet`, `holdout.parquet` и `holdout_shifted.parquet`. Исходные данные, обученная модель и прогнозы исключены из Git. Для расчёта тестовых метрик нужны также `holdout_labels.parquet` и `holdout_shifted_labels.parquet`. Без них соответствующие значения в JSON остаются `null`.

Контейнер читает данные в режиме только для чтения. Пользователю с UID 1000 нужна запись в `model/`, `predictions/`, `student_template/` и `notebooks/`.

```bash
docker compose up -d --build --wait
docker compose exec -T spark python - < docker/check.py
docker compose exec spark jupyter server list
```

Для входа в [JupyterLab](http://127.0.0.1:8888/lab) используйте токен из последней команды. Во время работы приложения [Spark UI](http://127.0.0.1:4040) доступен на порту 4040 или 4041.

## Обучение и прогнозирование

Обучение обновляет `model/churn` и `student_template/metrics.json`. Каждый запуск прогнозирования заменяет содержимое соответствующего выходного каталога.

```bash
docker compose exec -T spark spark-submit --master 'local[4]' --driver-memory 4g \
  student_template/train.py --train data/train.parquet --out model/churn

for name in holdout holdout_shifted; do
  docker compose exec -T spark spark-submit --master 'local[4]' --driver-memory 4g \
    student_template/predict.py --model model/churn \
    --input "data/${name}.parquet" --out "predictions/${name}.parquet"
done
```

## Проверки и остановка

```bash
docker compose exec -T spark python -B - < docker/check_review.py
docker compose exec -T spark python -B - < docker/check_predictions.py
docker compose down
```
