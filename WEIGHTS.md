# Проверка готовых моделей

Для проверки одной модели нужен только её ZIP. Для воспроизведения
`answer.csv` используйте `catboost.zip`. У Last Match нет обучаемых весов.

| Архив | Размер, МБ | Macro-F1 на val |
|---|---:|---:|
| `catboost.zip` | 3,5 | 0,830618 |
| `span_ranker.zip` | 110,8 | 0,797966 |
| `cross_encoder.zip` | 109,6 | 0,770621 |
| `extractive_qa.zip` | 109,2 | 0,808180 |

Каждый архив содержит каталог с именем модели, её веса и манифест с
конфигурацией и порогом. В нейросетевые архивы также включены конфигурация
энкодера и токенизатор. Для Extractive QA выбрана пятая эпоха из запуска,
приведённого в README.

## Получение архива

В корне проекта выполните `task install` и `task prepare`. Выберите модель
и создайте каталог для архива.

```bash
model=catboost
mkdir -p artifacts/weights
```

Если архив передан вместе с решением, положите его в `artifacts/weights/`.
Если веса опубликованы в GitHub Releases под тегом `weights-v1`, скачайте
нужный ZIP со страницы релиза или выполните в клоне репозитория

```bash
gh release download weights-v1 --pattern "$model.zip" --dir artifacts/weights
```

## Оценка на CPU

Проверьте контрольную сумму ZIP по таблице ниже и распакуйте его.
Для другой модели измените переменную `model` на имя архива без `.zip`.

```bash
uv run --locked python -m zipfile -e "artifacts/weights/$model.zip" artifacts/weights
HF_HUB_OFFLINE=1 task predict MODEL="$model" MODEL_DIR="artifacts/weights/$model" \
  DEVICE=cpu SPLIT=val FILE="artifacts/${model}_val.csv"
task evaluate SPLIT=val FILE="artifacts/${model}_val.csv"
```

Для получения итогового файла из распакованного CatBoost выполните

```bash
task predict MODEL=catboost MODEL_DIR=artifacts/weights/catboost SPLIT=test FILE=answer.csv
task validate-submission FILE=answer.csv
```

## SHA-256 архивов

В macOS используйте `shasum -a 256 "artifacts/weights/$model.zip"`,
в Linux — `sha256sum "artifacts/weights/$model.zip"`.

```text
f3c29ba40866a9dff35a34bad709cb41a34bd32ea3bb699b13e60109b556a5de  catboost.zip
99452d3c5804e42aa3847b2aac1e2739300bfd4ec08456b17137b2468489cba5  span_ranker.zip
b7879c34060896e780949197f1bc8177dd8f94472eee08a0d06837b451bac388  cross_encoder.zip
438ebaac9dd0cb507a6a9c60b83978b29a34e79556372c38a6805a7a54fd2f29  extractive_qa.zip
```
