# Прогноз оттока клиентов

Учебный проект по бинарной классификации на PySpark 4.0.1. Модель GBT оценивает вероятность ухода клиента. Лучшая средняя PR-AUC на трёх фолдах обучающей выборки составила 0,523844.

## Структура

- [student_template](student_template/) — подготовка признаков, обучение и прогнозирование.
- [Отчёт](student_template/report.md) и [метрики](student_template/metrics.json) — результаты экспериментов и [замеры Spark](evidence/).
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

После оценки обеих выборок скрипт сохраняет модель в `model` и обновляет `student_template/metrics.json`. Копия метрик находится в `model/_metrics.json`, идентификатор запуска Spark — в `model/_run_id`. При ошибке замены JSON скрипт восстанавливает прежнюю модель. Не запускайте два обучения одновременно с одними путями вывода.

Проверка прогнозов сверяет обе копии метрик, а затем сравнивает каждую строку Parquet с результатом модели. [Журнал запуска и проверки](evidence/run.txt) содержит число строк, число положительных прогнозов и диапазон вероятностей.

[Сценарий проверки](docker/template_cli.sh) выполняет команды преподавателя с путями `train.py`, `predict.py`, `data/` и `model/` во временном каталоге контейнера. Через символические ссылки прогнозы попадают в `predictions/holdout.parquet` и `predictions/holdout_shifted.parquet`. Повторный запуск заменяет модель и эти прогнозы.

```bash
docker compose exec -T spark bash < docker/template_cli.sh
```

## Дополнительные эксперименты

[Сравнение моделей с утечками и без них](evidence/leakage.txt) использует только внутреннее разбиение train. Скрипт не сохраняет экспериментальные модели. Второй скрипт измеряет время агрегации в EDA. Третий запускает обучение дважды и сравнивает метрики. Обе модели создаются во временных каталогах контейнера. [Журнал полных запусков](evidence/benchmark_train.txt) содержит время и результаты для каждой комбинации параметров.

```bash
docker compose exec -T spark python -B - < evidence/leakage.py
docker compose exec -T spark python -B - < evidence/benchmark_eda.py
docker compose exec -T spark python -B - < evidence/benchmark_train.py
```

## Проверки и остановка

```bash
docker compose exec -T spark python -B - < docker/check_review.py
docker compose exec -T spark python -B - < docker/check_predictions.py
docker compose down
```
