# Проверка готовых моделей

Для воспроизведения `answer.csv` используйте **[extractive_qa_mbert.zip](https://github.com/Artemmeteo/avito-buyer-price-extraction/releases/download/weights-v1/extractive_qa_mbert.zip)**.
Эта модель получила Macro-F1 0,83274 на Stepik. Для проверки любой другой модели
достаточно одного соответствующего ZIP из [релиза weights-v1](https://github.com/Artemmeteo/avito-buyer-price-extraction/releases/tag/weights-v1).

| Архив | Модель | Размер, МБ | Macro-F1 на val | Macro-F1 на Stepik |
|---|---|---:|---:|---:|
| `extractive_qa_mbert.zip` | Extractive QA (mBERT) | 663,8 | 0,830587 | 0,83274 |
| `catboost.zip` | CatBoostRanker | 3,5 | 0,830618 | 0,83149 |
| `span_ranker.zip` | Shared Encoder Span Ranker | 110,8 | 0,797966 | — |
| `cross_encoder.zip` | Cross-Encoder Ranker | 109,6 | 0,770621 | — |
| `extractive_qa.zip` | Extractive QA (RuBERT-tiny2) | 109,2 | 0,808180 | — |

Каждый архив содержит веса и манифест с конфигурацией и порогом.
Нейросетевые архивы также включают конфигурацию энкодера и токенизатор.
У Last Match нет обучаемых весов.

## Получение архива

В корне проекта выполните `task install` и `task prepare`.
Для mBERT оставьте значение `model` как в примере. Для другой модели
укажите имя нужного архива без `.zip`. Выполняйте следующие блоки в одном терминале.

```bash
model=extractive_qa_mbert
mkdir -p artifacts/weights
```

Скачайте архив в `artifacts/weights/` со страницы релиза или через GitHub CLI.

```bash
gh release download weights-v1 --repo Artemmeteo/avito-buyer-price-extraction \
  --pattern "$model.zip" --dir artifacts/weights
```

Проверьте [SHA-256 архива](#sha-256-архивов) и распакуйте веса.
Обе модели QA запускаются с `MODEL=extractive_qa`. Каталог с весами определяет энкодер.

```bash
uv run --locked python -m zipfile -e "artifacts/weights/$model.zip" artifacts/weights
model_dir="artifacts/weights/$model"
architecture="$model"
if [ "$model" = extractive_qa_mbert ]; then architecture=extractive_qa; fi
```

## Проверка на val

Первая команда формирует ответы на CPU, вторая вычисляет Macro-F1 и F1 по вертикалям.

```bash
HF_HUB_OFFLINE=1 task predict MODEL="$architecture" MODEL_DIR="$model_dir" \
  DEVICE=cpu SPLIT=val FILE="artifacts/${model}_val.csv"
task evaluate SPLIT=val FILE="artifacts/${model}_val.csv"
```

## Получение ответов на test

Для mBERT результат сохраняется в `answer.csv`. Для остальных моделей используется
отдельный файл в `artifacts/`. Команда `validate-submission` проверяет формат и все 3 349 ID.

```bash
output="artifacts/answer_${model}.csv"
if [ "$model" = extractive_qa_mbert ]; then output=answer.csv; fi
HF_HUB_OFFLINE=1 task predict MODEL="$architecture" MODEL_DIR="$model_dir" \
  DEVICE=cpu SPLIT=test FILE="$output"
task validate-submission FILE="$output"
```

## SHA-256 архивов

В macOS используйте `shasum -a 256 "artifacts/weights/$model.zip"`,
в Linux — `sha256sum "artifacts/weights/$model.zip"`.

```text
f3c29ba40866a9dff35a34bad709cb41a34bd32ea3bb699b13e60109b556a5de  catboost.zip
99452d3c5804e42aa3847b2aac1e2739300bfd4ec08456b17137b2468489cba5  span_ranker.zip
b7879c34060896e780949197f1bc8177dd8f94472eee08a0d06837b451bac388  cross_encoder.zip
438ebaac9dd0cb507a6a9c60b83978b29a34e79556372c38a6805a7a54fd2f29  extractive_qa.zip
3030a46bf6b36621c7a85b887ae7aecdbebc7009bcb144a41434f156566295c8  extractive_qa_mbert.zip
```
