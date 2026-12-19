# Извлечение цены покупателя из диалога

Для каждого `chat_id` нужно вернуть максимальную приемлемую цену в исходном написании
или `NONE`. Категории Goods, Transport, Realty и Services имеют равный вес.

Проект поддерживает исследование данных, оценку покрытия кандидатов, обучение
CatBoostRanker на CPU, пакетный инференс и проверку формата ответа. Для сравнения
доступна диагностическая модель `last_match`. [План экспериментов](docs/plan.md).

## Локальный запуск

Установите [uv](https://docs.astral.sh/uv/) и [Task](https://taskfile.dev/).
Из корня проекта выполните

```bash
task install
task prepare
task eda
```

Команды `task prepare` и `task eda` можно запускать независимо. При первом запуске
проект загрузит [исходный архив Stepik](https://stepik.org/media/attachments/lesson/2756239/Данные_для_кандидатов.zip)
и проверит SHA-256 архива и трёх CSV. Повторный запуск использует локальные файлы
после проверки их SHA-256. При неполном наборе добавляются только недостающие CSV.
Если содержимое отличается от зафиксированной версии, команда завершится с ошибкой
и сохранит ваши файлы. Укажите пустой каталог, чтобы загрузить чистую копию.

Для локальных файлов скопируйте `.env.example` в `.env` и задайте
`BUYER_PRICE_DATA_DIR` — каталог с оригинальными `train.csv`, `val.csv`, `test.csv`.
Значение по умолчанию — `data/Данные_для_кандидатов/`.
`BUYER_PRICE_ARTIFACTS_DIR` задаёт путь к результатам (по умолчанию `artifacts/`).
Отдельно доступны `task data` для загрузки и `task validate-data` для проверки схемы.

Для кода используем Python 3.12 и версии из `uv.lock`. Команда `task hooks`
устанавливает Git-хуки. Команда `task check` проверяет форматирование, выводы
ноутбука и тесты на синтетических данных. Для CPU-тестов CatBoost команды
`task test` и `task check`, CI и pre-push автоматически подключают группу
`catboost`. Базовая установка `task install` её не включает.
Подготовка, EDA и оценка работают автономно без Docker и MLflow. Трекинг по
умолчанию отключён (`BUYER_PRICE_TRACKING_ENABLED=false` в `.env.example`).

## Подготовка данных и EDA

Команда `task prepare` проверяет типы сообщений и очищает train. Из 19 876 строк
исключены 6 строк с конфликтующими метками для трёх ID, 7 лишних копий и 2 совпадения
с val. Официальная val сохраняется целиком. Исходные CSV остаются в каталоге данных.

- `artifacts/prepared/train.parquet` содержит исходные поля и колонку `split`.
  Из 19 861 строки для обучения отведено 15 887 (`train`), для настройки порогов
  и ранней остановки — 3 974 (`holdout`).
- `artifacts/prepared/manifest.json` содержит параметры разбиения, число исключений
  и SHA-256 файлов. В [configs/data.yaml](configs/data.yaml) установлены
  `seed: 42` и доля holdout 20%. В каждой паре «вертикаль и наличие цены» выбираем
  долю групп одинаковых payload по хешу seed и payload. Для группы из разных
  вертикалей берём страту первой строки по строковому ID.

[Ноутбук на Polars](notebooks/01_eda.ipynb) показывает частоты цен и форматов,
длины диалогов, пересечения выборок, точное покрытие кандидатов и диагностику
ошибок выбора. Квантили длин заданы в [configs/eda.yaml](configs/eda.yaml).
В [configs/candidates.yaml](configs/candidates.yaml) параметр `boundary_variants`
включает дополнительные числовые форматы и варианты границ, а `word_prices` —
суммы словами. При двух значениях `false` генератор воспроизводит исходный Regex.
Команда `task eda` установит зависимости группы `eda` и сохранит локальный
отчёт `artifacts/01_eda.html`. Перед коммитом очистите выводы ячеек.
Переписки, подготовленный Parquet, CSV, веса и `.env` исключены из Git.

## Обучение и повторный запуск CatBoost

После `task prepare` выполните

```bash
task train MODEL=catboost
```

Для записи в работающий локальный MLflow запустите команду с
`BUYER_PRICE_TRACKING_ENABLED=true`. По умолчанию Task использует
`CONFIG=configs/models/catboost.yaml` и `CANDIDATES_CONFIG=configs/candidates.yaml`.
Оба пути можно переопределить. Эквивалентная команда CLI

```bash
uv run --locked --group catboost --group tracking buyer-price train --model catboost \
  --config configs/models/catboost.yaml --candidates-config configs/candidates.yaml
```

Для ранней остановки используется holdout Pool. Глобальный порог выбирается
по Macro-F1 на полном holdout, затем модель оценивается на всей val.
Время обучения складывается из времени построения Pool и вызова `fit`.
Размер `model.cbm` измеряется в десятичных МБ.

Команда печатает оба Macro-F1 и пути к запуску и модели. В каталоге
`artifacts/experiments/catboost/<UUID>/` находятся ответы на val в `predictions.csv`,
ответы на holdout в `holdout_predictions.csv`, файлы `metrics.json`, `result.json`,
`run.json` и `training_report.json` со счётчиками Pool, весами и важностью признаков.
Передайте напечатанный путь к каталогу `model/` в `MODEL_DIR` (в CLI — `--model-dir`).
При загрузке проверяются схема признаков и SHA-256 модели. Порог и настройки
генератора берутся из `manifest.json`.

После двух дополнительных экспериментов выбран исходный baseline
`catboost.yaml` (holdout Macro-F1 0,816516, val Macro-F1 0,830618).
Результаты и аргументация приведены в [docs/catboost.md](docs/catboost.md).
Команда для воспроизведения обучения с той же конфигурацией

```bash
BUYER_PRICE_TRACKING_ENABLED=false task train MODEL=catboost \
  CONFIG=configs/models/catboost.yaml CANDIDATES_CONFIG=configs/candidates.yaml
```

Для выбранной локальной модели путь хранится в `artifacts/baselines/catboost-best.json`.
Следующие команды воспроизводят инференс из этого bundle и проверку формата.

```bash
model_dir='artifacts/experiments/catboost/fb4c0ec8-6aa1-4372-ac47-6d64bfe534ac/model'
export BUYER_PRICE_TRACKING_ENABLED=false
task predict MODEL=catboost MODEL_DIR="$model_dir" SPLIT=val FILE=artifacts/catboost_val.csv
task evaluate SPLIT=val FILE=artifacts/catboost_val.csv
task predict MODEL=catboost MODEL_DIR="$model_dir" SPLIT=holdout FILE=artifacts/catboost_holdout.csv
task evaluate SPLIT=holdout FILE=artifacts/catboost_holdout.csv
task experiment MODEL=catboost MODEL_DIR="$model_dir" SPLIT=val
task predict MODEL=catboost MODEL_DIR="$model_dir" SPLIT=test FILE=artifacts/baselines/answer.csv
task validate-submission FILE=artifacts/baselines/answer.csv
```

При повторном обучении подставьте новый путь к `model/` из вывода `task train`.

## Генерация предсказаний

Диагностическая модель `last_match` выбирает последнее совпадение исходного Regex
в репликах покупателя или возвращает `NONE`. Для проверки pipeline выполните

```bash
task candidates SPLIT=val
task predict MODEL=last_match SPLIT=val FILE=artifacts/last_match_val.csv
task evaluate FILE=artifacts/last_match_val.csv
task predict MODEL=last_match SPLIT=test FILE=artifacts/last_match_test.csv
task validate-submission FILE=artifacts/last_match_test.csv
```

Для `predict` доступны выборки val, holdout и test. Укажите модель и выборку
явно. Для val и holdout обязательно передайте FILE. Для test значение FILE
по умолчанию — `answer.csv`. Выборки holdout и train требуют предварительного
`task prepare`. Размер батча (64 диалога по умолчанию) задаётся в
[configs/pipeline.yaml](configs/pipeline.yaml).
Команда `task candidates` поддерживает train, holdout и val и выводит
число покрытых эталонов, Candidate Recall по вертикалям, micro recall, среднее
число кандидатов и oracle Macro-F1.

## Локальная оценка и проверка файла

Для готовых предсказаний в формате `chat_id,target_price` выполните

```bash
task evaluate FILE=artifacts/val_predictions.csv
task validate-submission FILE=answer.csv
```

Для проверки оценщика можно создать файл,
в котором для всех ID из val предсказано `NONE`:

```bash
uv run --locked python - <<'PY'
import polars as pl
from buyer_price.config import Settings

settings = Settings()
settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
pl.read_csv(
    settings.data_dir / "val.csv", columns=["chat_id"], infer_schema=False
).with_columns(pl.lit("NONE").alias("target_price")).write_csv(
    settings.artifacts_dir / "val_none.csv"
)
PY
task evaluate FILE=artifacts/val_none.csv
```

Для полного исходного val ожидается Macro-F1 0. Если задан собственный
`BUYER_PRICE_ARTIFACTS_DIR`, передайте путь к файлу из этого каталога.

Для внутреннего сравнения после `task prepare` используйте отдельный файл
с предсказаниями по строкам holdout и команду
`task evaluate SPLIT=holdout FILE=artifacts/holdout_predictions.csv`.
При чтении Parquet проверяется его SHA-256 из манифеста.

По умолчанию `task evaluate` сопоставляет строки со всей `val.csv` по строковым ID
и выводит C, P, T, Precision, Recall и F1 каждой вертикали. При нулевом знаменателе
для Precision или Recall выводим 0. Команда `task validate-submission` сверяет ID
с `test.csv`, проверяет заголовок, дубликаты, число полей и заполненность цены. Цена с запятой должна быть в двойных кавычках.

Для каждой категории считаем `2C / (P + T)`. Здесь C — точные совпадения цен,
P — число предсказаний цены, T — число эталонных цен. Совпадения `NONE` пропускаем.
Результат — среднее четырёх F1. Пример из условия и пограничные случаи
проверяются [тестами](tests/test_evaluation.py).

## Запуск эксперимента

Для автономной оценки на полной val или подготовленном holdout выполните

```bash
BUYER_PRICE_TRACKING_ENABLED=false uv run --locked buyer-price experiment --model last_match --split val
BUYER_PRICE_TRACKING_ENABLED=false task experiment MODEL=last_match SPLIT=holdout
```

Для holdout сначала выполните `task prepare`. Команда Task подключает группу
`tracking`. Обычный запуск через uv при выключенном трекинге работает с базовыми
зависимостями для `last_match`. Размер батча берётся из `configs/pipeline.yaml`,
seed — из `configs/data.yaml` для `last_match` и манифеста модели для CatBoost.
При оценке готовой модели время обучения равно нулю. Замер инференса
охватывает вызов `predict_dialogues` вместе с проверкой ответов.

Каждый запуск создаёт отдельный каталог. По умолчанию результаты находятся
в `artifacts/experiments/last_match/<UUID>/`. Переменная `BUYER_PRICE_ARTIFACTS_DIR`
задаёт путь вместо `artifacts/`. В каталоге запуска четыре файла.

- `predictions.csv` с ответами для повторного запуска `task evaluate FILE=...`
  с той же выборкой `SPLIT`.
- `metrics.json` с числовыми значениями метрик и времени.
- `result.json` с именем модели, seed, выборкой, счётчиками, временем,
  доступным Git-коммитом и SHA-256 файла `val.csv` либо `prepared/train.parquet`.
- `run.json` с полем `mlflow_run_id`. До успешной записи в MLflow оно равно `null`.

## Трекинг экспериментов

Локальный MLflow 3.18.2 использует PostgreSQL и RustFS. Для
проверки установки выполните `task mlflow:up`, затем `task mlflow:smoke`.
Интерфейс доступен по адресу [http://127.0.0.1:5001](http://127.0.0.1:5001).
Настройки, команды повседневной работы, проверка после перезапуска и диагностика
описаны в [руководстве MLflow](docs/mlflow.md).

Для записи результата на работающий локальный сервер выполните

```bash
BUYER_PRICE_TRACKING_ENABLED=true task experiment MODEL=last_match SPLIT=val
```

После локального сохранения адаптер передаёт в MLflow метаданные, агрегированные
метрики и `metrics.json`. При обучении оба сплита записываются в один run
вместе с `model/model.cbm` и `model/manifest.json`. CSV и отчёт обучения
остаются локально. При ошибке трекера
команда завершается с ошибкой и показывает путь к сохранённым результатам.

## Наблюдение, повлиявшее на выбор модели

На исходной val выбор последнего числового выражения из реплик покупателя дал
Macro-F1 **0,496680**. Среди кандидатов был точный эталон в 1 212 из 1 264 диалогов
с ценой. Из 52 пропусков шаблона 13 относятся к ценам без цифр.
В Services эвристика вернула 379 цен, точных совпадений было 30 при 47 эталонах.

Один тип ошибки в Services — извлечение веса груза как цены. Синтетический пример
«Нужно перевезти 40 кг» даёт ответ `40` при эталоне `NONE`. Поэтому признаки
CatBoost учитывают контекст числа, в частности единицы измерения. Каждая
группа кандидатов заканчивается явным вариантом `NONE`.

Расширенный генератор покрыл 1 247 из 1 264 эталонов на val. Среднее число
кандидатов на диалог выросло с 1,35 до 1,83 без учёта `NONE`. При идеальном
выборе из этих кандидатов Macro-F1 достигает 0,989897. Сравнение на внутреннем
train и полной val воспроизводит `task eda`.

## Передача кода в Colab

`task colab` формирует `artifacts/buyer-price-colab.zip` из клиентского кода, конфигураций,
ноутбука без outputs и файлов установки. Для Colab достаточно клиентских команд из
архива. Загрузите ZIP в `/content` на Colab и выполните
следующую ячейку. Данные загрузятся напрямую со Stepik в виртуальную машину.

```python
%pip -q install uv
!unzip -oq /content/buyer-price-colab.zip -d /content/buyer-price
%cd /content/buyer-price
!uv sync --locked --no-dev --group eda
!uv run --locked --no-dev --group eda buyer-price prepare
!uv run --locked --no-dev --group eda jupyter nbconvert --execute --to html --output-dir=artifacts notebooks/01_eda.ipynb
```

Скопируйте нужные результаты из временной VM до завершения сессии.
Перед подключением Colab к локальному трекингу согласуем защищённый туннель,
аутентификацию и хранение секрета в Colab.
