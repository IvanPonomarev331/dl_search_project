# Unix problem search

Учебный поисковик похожих Unix-проблем на CQADupStack Unix.
Сейчас реализованы подготовка корпуса, его проверка и загрузка через PyTorch.

## Структура

```text
main.py                         # точка входа для воспроизводимых этапов
configs/corpus.json             # источник, фиксированный revision, SHA256, seed
src/
  data/
    prepare.py                  # скачивание, проверка и подготовка файлов
    dataset.py                  # UnixCorpusDataset(torch.utils.data.Dataset)
    loader.py                   # create_corpus_loader → DataLoader
tests/                          # проверки целостности и батчинга
data/                           # создаётся командой prepare-data
  raw/cqadupstack-unix/          # неизменённые исходные файлы
  processed/cqadupstack-unix/
    corpus.jsonl                # вопросы со ссылками на Stack Exchange
    benchmark/
      queries.jsonl             # готовые запросы CQADupStack
      qrels.tsv                 # готовые бинарные оценки дубликатов
    manifest.json               # происхождение, количества, хеши результатов
artifacts/data/
  cqadupstack-unix.json          # статистика и результаты проверки корпуса
```

Код подготовки данных находится в `src/data/`, сами файлы — в корневой `data/`.
`data/raw/`, `data/processed/`, `artifacts/` и `.venv/` исключены из Git.
Модули поиска и метрик добавим в `src/` на следующих этапах.

## Запуск

Нужен Python 3.12 или новее. Версии PyTorch и NumPy зафиксированы в `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py prepare-data
```

После установки окружения подготовка воспроизводится одной командой:

```bash
python main.py prepare-data
```

Команда скачивает snapshot с зафиксированного revision, проверяет SHA256 и ожидает
47 382 документа, 1 072 запроса и 1 693 оценки релевантности. Она проверяет уникальность
ID, ссылки из qrels и отсутствие пересечения ID запросов с корпусом. Статистика включает
пустые поля, повторы текста и длины тел вопросов в словах, разделённых пробелами.

Повторный запуск использует проверенный локальный кэш и пересоздаёт результаты
побайтово одинаково. Для проверки хешей исходных файлов сеть не нужна.
Если кэш повреждён, команда завершится с указанием файла: его нужно удалить и повторить
подготовку. Проверки проходят до публикации подготовленных данных.

## Dataset и DataLoader

```python
from src.data.dataset import UnixCorpusDataset
from src.data.loader import create_corpus_loader

dataset = UnixCorpusDataset("data/processed/cqadupstack-unix/corpus.jsonl")
loader = create_corpus_loader(dataset, batch_size=32)

for batch in loader:
    document_ids = batch["_id"]
    texts = batch["search_text"]
    # Передать тексты в индексатор или токенизатор модели.
    break
```

Один элемент — словарь со строковыми полями:

| Поле | Содержимое |
|---|---|
| `_id` | Исходный ID вопроса |
| `title` | Исходный заголовок |
| `text` | Исходное тело вопроса |
| `url` | Ссылка на вопрос Unix & Linux Stack Exchange |
| `search_text` | `title + "\n\n" + text`, формируется при чтении элемента |

В батче каждое поле становится списком строк. По умолчанию сохраняется порядок
корпуса, `num_workers=0`, последний неполный батч включён. Для перемешивания:
`create_corpus_loader(dataset, shuffle=True, seed=20260605)`.
Два новых лоадера с одним seed дают одинаковую последовательность; следующие эпохи
одного перемешиваемого лоадера используют продолжающееся состояние его генератора.

Корпус загружается в память. Исходные пробелы, код, пути и регистр сохраняются;
токенизация будет зависеть от конкретного поискового метода. Повторы тел вопросов
с разными ID остаются в корпусе, чтобы сохранялась совместимость с qrels.

## Происхождение данных

Используется [MTEB snapshot CQADupStack Unix](https://huggingface.co/datasets/mteb/cqadupstack-unix/tree/3197b09145642430d9db451fcdc1e1987e54d74c),
revision `3197b09145642430d9db451fcdc1e1987e54d74c`.
Авторы исходного [CQADupStack](https://github.com/D1Doris/CQADupStack) —
Hoogeveen, Verspoor и Baldwin. Тексты происходят из дампа Stack Exchange от 26.09.2014;
исходная [публикация](https://eltimster.github.io/www/pubs/adcs2015.pdf) указывает
CC BY-SA 3.0. Метка Apache-2.0 в карточке зеркала MTEB не используется здесь
как лицензия на тексты вопросов. Происхождение сохраняется в manifest, а каждому
документу добавляется ссылка на исходную страницу.

Готовый benchmark оценивает дубликаты вопросов. Для проекта отдельно подготовим
собственные запросы и градуированные оценки 0–2: готовые qrels их не заменяют.
Ответов Stack Exchange в этом корпусе нет.

## Проверки

```bash
python -m unittest discover -s tests -v
```

Тесты используют маленькие локальные фикстуры: проверяют сохранение текста,
детерминированность подготовки и shuffle, целостность скачивания, ссылки qrels,
ошибочные записи, полноту батчей и защиту исходных записей от изменения.
