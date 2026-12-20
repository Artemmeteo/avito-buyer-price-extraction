# Извлечение максимальной цены покупателя из диалога

## Воспроизведение answer.csv

Чтобы получить `answer.csv` без обучения, используйте готовый CatBoostRanker.
Список архивов, контрольные суммы и команды для проверки качества на `val`
приведены в [WEIGHTS.md](./WEIGHTS.md).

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

### Запуск с готовыми весами

Выберите `catboost` для воспроизведения итогового ответа и создайте каталог
для весов. Для запуска другой модели замените `catboost` на `span_ranker`,
`cross_encoder` или `extractive_qa`.

```bash
model=catboost
mkdir -p artifacts/weights
```


Веса опубликованы в релизе `weights-v1`, скачайте архив выбранной модели
из клона репозитория с помощью [GitHub CLI](https://cli.github.com/).

```bash
gh release download weights-v1 --pattern "$model.zip" --dir artifacts/weights
```

Распакуйте архив и сохраните путь к каталогу модели.

```bash
uv run --locked python -m zipfile -e "artifacts/weights/$model.zip" artifacts/weights
model_dir="artifacts/weights/$model"
```

Запустите модель на CPU для тестовой выборки. Первая команда запишет
предсказания в `answer.csv`, вторая проверит формат и все 3 349 идентификаторов.

```bash
task predict MODEL="$model" MODEL_DIR="$model_dir" DEVICE=cpu SPLIT=test FILE=answer.csv
task validate-submission FILE=answer.csv
```

### Самостоятельное обучение CatBoostRanker

Этот шаг нужен только для обучения модели с нуля.

```bash
task train MODEL=catboost
```

`task train` обучает CatBoostRanker на CPU и выводит метрики и путь к модели.
Выполните следующую команду и вставьте путь из строки `Saved model to` целиком,
включая каталог `model`.

```bash
read -r model_dir
```

Сформируйте ответы и проверьте формат CSV и совпадение всех 3 349 идентификаторов с тестовой выборкой.

```bash
task predict MODEL=catboost MODEL_DIR="$model_dir" SPLIT=test FILE=answer.csv
task validate-submission FILE=answer.csv
```

### Запуск нейросетевых моделей

Для обучения одной из моделей локально выполните соответствующую команду.
Для каждого нового запуска укажите отдельный пустой каталог чекпойнтов.

```bash
task train MODEL=span_ranker DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/span_ranker
task train MODEL=cross_encoder DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/cross_encoder
task train MODEL=extractive_qa DEVICE=auto CHECKPOINT_DIR=artifacts/checkpoints/extractive_qa
```

Для обучения на GPU в Google Colab выполните `task colab`, откройте
[Shared Encoder](notebooks/03_span_ranker.ipynb),
[Cross-Encoder](notebooks/04_cross_encoder.ipynb) или
[Extractive QA](notebooks/05_extractive_qa.ipynb).
Выберите GPU, загрузите `artifacts/buyer-price-colab.zip` в первой ячейке
и выполните ячейки по порядку. Скачайте и распакуйте архив результата.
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

| Модель | Holdout Macro-F1 | Val Macro-F1 |
|---|---:|---:|
| CatBoostRanker | 0,816516 | 0,830618 |
| Shared Encoder Span Ranker | 0,806162 | 0,797966 |
| Cross-Encoder Ranker | 0,763454 | 0,770621 |
| Extractive QA | 0,803808 | 0,808180 |

**Для сдачи выбран CatBoostRanker (на тестовых данных выбил 0.83).** На полной val он получил F1 0,903937
в Goods, 0,914286 в Transport, 0,845426 в Realty и 0,658824 в Services.

Extractive QA восстановила 9 из 26 цен holdout вне набора кандидатов.
По сравнению с CatBoost она пропустила на 12 цен меньше, выдала на 12
ложных цен больше и ошиблась при выборе фрагмента ещё в 16 диалогах.


Для повторной проверки выбранного CatBoostRanker используйте сохранённый путь к модели.

```bash
task predict MODEL=catboost MODEL_DIR="$model_dir" SPLIT=val FILE=artifacts/catboost_val.csv
task evaluate SPLIT=val FILE=artifacts/catboost_val.csv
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
