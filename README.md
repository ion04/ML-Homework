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

Поместите в `data/` три файла задания — `train.parquet`, `holdout.parquet` и `holdout_shifted.parquet`. Исходные данные, обученная модель и прогнозы исключены из Git. Для расчёта тестовых метрик нужны также `holdout_labels.parquet` и `holdout_shifted_labels.parquet`. Если файла с метками нет, обе метрики соответствующей выборки в JSON получают числовую заглушку `0.0` из шаблона. Фактическое качество в этом случае неизвестно.

Контейнер читает данные в режиме только для чтения. Пользователю с UID 1000 нужна запись в `model/`, `predictions/`, `student_template/` и `notebooks/`.

```bash
docker compose up -d --build --wait
docker compose exec -T spark python - < docker/check.py
docker compose exec spark jupyter server list
```

Для входа в [JupyterLab](http://127.0.0.1:8888/lab) используйте токен из последней команды. Во время работы приложения [Spark UI](http://127.0.0.1:4040) доступен на порту 4040 или 4041.

## Обучение и прогнозирование

Обучение сохраняет лучшую модель в `model/` и записывает метрики в `student_template/metrics.json`. Идентификатор запуска Spark выводится в журнал. Используйте отдельные локальные каталоги для модели и прогнозов. Повторный запуск заменяет результаты.

[Сценарий проверки](docker/template_cli.sh) запускает обучение и прогнозирование с аргументами из задания. Прогнозы сохраняются в `predictions/holdout.parquet` и `predictions/holdout_shifted.parquet`.

```bash
docker compose exec -T spark bash < docker/template_cli.sh
```

## Дополнительные эксперименты

- [Утечки и искусственный сдвиг](evidence/leakage.txt). Четыре GBT обучаются на части train. Качество измеряется на оставшейся части с настоящими метками до и после изменения признаков. На двух тестовых выборках сравниваются только прогнозы.
- [Партиции](evidence/partitions.txt). Для 2, 4, 8 и 200 разделов измеряется время `Pipeline.fit` после заполнения кэша. Запускайте отдельно от других вычислений Spark.
- [Агрегации EDA](evidence/run.txt) и [полное обучение](evidence/benchmark_train.txt). Последний скрипт запускает обучение дважды во временных каталогах и сравнивает метрики.

Эти эксперименты не перезаписывают итоговую модель и `metrics.json`.

```bash
docker compose exec -T spark python -Bu - < evidence/leakage.py
docker compose exec -T spark python -Bu - < evidence/partitions.py
docker compose exec -T spark python -B - < evidence/benchmark_eda.py
docker compose exec -T spark python -B - < evidence/benchmark_train.py
```

## Проверки и остановка

Первая проверка охватывает пути, выбор последней стадии Spark и повторное сохранение модели. Вторая сверяет схему, идентификаторы и прогнозы для каждой строки с результатом сохранённой модели. В [журнале](evidence/run.txt) приведены результаты основного запуска.

```bash
docker compose exec -T spark python -B - < docker/check_review.py
docker compose exec -T spark python -B - < docker/check_predictions.py
docker compose down
```
