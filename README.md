# Извлечение максимальной цены покупателя из диалога

## Воспроизведение answer.csv

**Основное решение — Extractive QA с mBERT. На тестовой выборке в Stepik оно получило Macro-F1 0,83274.**
Для воспроизведения достаточно одного архива с готовыми весами.
[WEIGHTS.md](./WEIGHTS.md) содержит контрольные суммы и инструкции для всех пяти моделей.

Понадобятся Python 3.12, [uv](https://docs.astral.sh/uv/) и [Task](https://taskfile.dev/).
Выполните команды из корня проекта в Bash или Zsh.

```bash
uv python install 3.12
task install
task prepare
```

`task install` устанавливает зависимости из `uv.lock`. Для запуска со своими копиями
исходных файлов положите `train.csv`, `val.csv` и `test.csv` в
`data/Данные_для_кандидатов/` до вызова `task prepare`. Команда скачает
недостающие файлы со Stepik и подготовит обучающую и контрольную выборки.

### Запуск mBERT с готовыми весами

Скачайте [extractive_qa_mbert.zip](https://github.com/Artemmeteo/avito-buyer-price-extraction/releases/download/weights-v1/extractive_qa_mbert.zip)
в `artifacts/weights/` или выполните команды с [GitHub CLI](https://cli.github.com/).

```bash
mkdir -p artifacts/weights
gh release download weights-v1 --repo Artemmeteo/avito-buyer-price-extraction \
  --pattern extractive_qa_mbert.zip --dir artifacts/weights
```

Распакуйте архив. В `MODEL` указывается архитектура `extractive_qa`,
а каталог `MODEL_DIR` определяет, какой энкодер и порог использовать.

```bash
uv run --locked python -m zipfile -e artifacts/weights/extractive_qa_mbert.zip artifacts/weights
model_dir=artifacts/weights/extractive_qa_mbert
```

Получите ответы на CPU и проверьте формат CSV и все 3 349 идентификаторов.
Команда `predict` перезапишет существующий `answer.csv`.

```bash
HF_HUB_OFFLINE=1 task predict MODEL=extractive_qa MODEL_DIR="$model_dir" DEVICE=cpu SPLIT=test FILE=answer.csv
task validate-submission FILE=answer.csv
```

Для сравнения с CatBoost или другими моделями используйте
[команды запуска с готовыми весами](./WEIGHTS.md#проверка-на-val).

### Самостоятельное обучение CatBoostRanker

Этот шаг нужен только для обучения CatBoost с нуля. Сохраните его ответы отдельно от mBERT.

```bash
task train MODEL=catboost
```

`task train` обучает CatBoostRanker на CPU и выводит метрики и путь к модели.
Выполните следующую команду и вставьте путь из строки `Saved model to` целиком,
включая каталог `model`.

```bash
read -r catboost_dir
```

Сформируйте ответы и проверьте формат CSV и совпадение всех 3 349 идентификаторов с тестовой выборкой.

```bash
task predict MODEL=catboost MODEL_DIR="$catboost_dir" SPLIT=test FILE=artifacts/answer_catboost.csv
task validate-submission FILE=artifacts/answer_catboost.csv
```

### Запуск нейросетевых моделей

Для обучения одной из моделей локально выполните соответствующую команду.
Для каждого нового запуска укажите отдельный пустой каталог чекпойнтов.

```bash
task train MODEL=span_ranker DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/span_ranker
task train MODEL=cross_encoder DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/cross_encoder
task train MODEL=extractive_qa DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/extractive_qa
```

По умолчанию Extractive QA использует [RuBERT-tiny2](configs/models/extractive_qa.yaml).
Для обучения с [многоязычным BERT (mBERT)](configs/models/extractive_qa_mbert.yaml)
укажите отдельный конфиг и каталог чекпойнтов.

```bash
task train MODEL=extractive_qa CONFIG=configs/models/extractive_qa_mbert.yaml \
  DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/extractive_qa_mbert
```

Для обучения на GPU в Google Colab выполните `task colab`, откройте
[Shared Encoder](notebooks/03_span_ranker.ipynb),
[Cross-Encoder](notebooks/04_cross_encoder.ipynb) или
[Extractive QA](notebooks/05_extractive_qa.ipynb).
Выберите GPU и загрузите `artifacts/buyer-price-colab.zip` в первой ячейке.
Для нового запуска с mBERT в ячейке с `use_drive` замените путь после
`--config` на `configs/models/extractive_qa_mbert.yaml` до запуска smoke-теста.
Выполните ячейки по порядку. Скачайте и распакуйте архив результата.
Для получения `answer.csv` укажите в `task predict` соответствующее имя модели
и путь к её каталогу `model` в `MODEL_DIR`.

## Как проверяли качество

После удаления дубликатов, конфликтующих меток и пересечений с валидацией
из 19 876 обучающих диалогов осталось 19 861. При разбиении с seed 42
учитывали вертикаль и наличие цены. Одинаковые переписки попадали в одну часть.
На 15 887 диалогах обучали модели, на 3 974 диалогах holdout выбирали
конфигурацию, момент остановки обучения и порог для ответа `NONE`.

Зафиксированные модели сравнивали на всех 3 621 диалогах `val.csv`.
Для каждой вертикали считали F1 по посимвольному совпадению цены с эталоном.
Итоговый Macro-F1 — среднее четырёх F1 с равными весами.
При несовпадении суммы, регистра или внутренних пробелов ответ учитывался
одновременно как лишнее предсказание и пропуск эталона.

| Модель | Holdout Macro-F1 | Val Macro-F1 | Test Macro-F1  |
|---|---:|---:|---:|
| **Extractive QA (mBERT)** | **0,844028** | 0,830587 | **0,83274** |
| CatBoostRanker | 0,816516 | **0,830618** | 0,83149 |
| Shared Encoder Span Ranker | 0,806162 | 0,797966 | — |
| Cross-Encoder Ranker | 0,763454 | 0,770621 | — |
| Extractive QA (RuBERT-tiny2) | 0,803808 | 0,808180 | — |


Для mBERT выбрали пятую эпоху и порог `-0,912314` по holdout.
Точное значение порога сохранено в манифесте модели.
В таблице приведён результат mBERT в Colab (CUDA, FP16). При повторном запуске
на CPU (FP32) с тем же порогом Macro-F1 на holdout составил 0,842610.
Различие в метриках затронуло только Services. На CPU модель вернула 116 цен,
из них 80 верных, в Colab — 117 и 81 соответственно. На val метрики совпали
по всем четырём вертикалям.

В обоих вариантах QA на один шаг оптимизатора приходится до 32 диалогов.
Для mBERT размер батча уменьшили
с 16 до 4, число шагов накопления градиентов увеличили с 2 до 8,
а скорость обучения энкодера снизили с 0,00003 до 0,00002.

mBERT показала лучший результат на holdout. На Stepik она опередила CatBoost
на 0,00125 Macro-F1. На полной val преимущество в 0,000031 осталось у CatBoost.

| F1 на val | Goods | Transport | Realty | Services |
|---|---:|---:|---:|---:|
| CatBoostRanker | 0,903937 | 0,914286 | 0,845426 | 0,658824 |
| Extractive QA (mBERT) | 0,933962 | 0,929239 | 0,836923 | 0,622222 |

На val mBERT ошиблась в 169 диалогах, CatBoost — в 198. При расчёте Macro-F1
каждая вертикаль имеет одинаковый вес, поэтому выигрыш в Goods и Transport
не полностью компенсировал отставание в Realty и Services.
На Services обе модели точно нашли 28 из 47 цен. CatBoost выдал 38 цен,
а mBERT — 43. При одинаковой полноте точность mBERT оказалась ниже
(0,6512 против 0,7368).

На holdout в 26 диалогах правильная цена отсутствовала среди кандидатов,
найденных регулярными выражениями. При проверке на CPU mBERT восстановила
10 таких цен, RuBERT-tiny2 — 9. Всего mBERT пропустила 62 цены против 93 у
CatBoost и вернула цену вместо `NONE` в 96 диалогах против 104 у CatBoost.

Для повторной проверки mBERT на val используйте распакованный архив.

```bash
HF_HUB_OFFLINE=1 task predict MODEL=extractive_qa MODEL_DIR=artifacts/weights/extractive_qa_mbert \
  DEVICE=cpu SPLIT=val FILE=artifacts/extractive_qa_mbert_val.csv
task evaluate SPLIT=val FILE=artifacts/extractive_qa_mbert_val.csv
```

## Пример ошибки

Модель на основе CatBoostRanker иногда пропускала цены, а также не способна была извлекать некоторые цены, которые писались словами, а не числами, из-за чего я перешел к рассмотрению нейросетевых архитектур, чтобы лучше улавливать контекст и распознавать цену, которая написана словами.

Также в одном из диалогов об услуге покупатель указал диапозон вес груза в кг.
Shared Encoder и Cross-Encoder вернули верхнюю границу диапазона как цену, но правильный ответ является `NONE`, так как не было сообщений о цене.
Чтобы проверить, помогает ли явная разметка числа в контексте, я сравнил
ошибки двух моделей на диалогах Services в holdout (отцепленная от train выборка). У Cross-Encoder
кол-во ложных цен при истине `NONE` снизилось с 51 до 45, но число
пропущенных цен выросло с 14 до 34. F1 в этой вертикали снизился с 0,636
до 0,511. Поэтому при выборе модели учитывали оба вида ошибок.

## Рассмотренные модели

- **Last Match** — базовое правило без обучения. Берёт последнюю похожую на цену запись в сообщениях покупателя. Если подходящих записей нет, возвращает `NONE`.
- **CatBoostRanker** ранжирует найденные варианты цены и `NONE` по признакам суммы, окружающих слов и положения реплики в диалоге.
- **Shared Encoder Span Ranker** один раз кодирует каждое окно диалога с помощью RuBERT. Для каждого варианта цены модель объединяет представление фрагмента с числовыми признаками и оценивает его в контексте диалога.
- **Cross-Encoder Ranker** выделяет границы каждого варианта цены специальными маркерами и отдельно передаёт фрагмент с контекстом в RuBERT. Полученные оценки сравниваются с оценкой `NONE`.
- **Extractive QA** получает вопрос о максимальной цене и диалог. Модель выбирает начало и конец ответа в одной реплике покупателя. Если оценка лучшего фрагмента не превышает порог, модель возвращает `NONE`.
  В первом варианте диалог кодирует компактный RuBERT-tiny2, во втором — более крупный многоязычный BERT с учётом регистра (`google-bert/bert-base-multilingual-cased`).
