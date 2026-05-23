# Локальний запуск крок за кроком

## 1. Перейти в папку проєкту

```bash
cd "/Users/sviatoslav/Documents/New project/Cherednikov_nosql_2"
```

## 2. Активувати virtualenv

Venv уже створено на Python 3.12:

```bash
source .venv/bin/activate
```

Перевірка:

```bash
python --version
```

Очікувано: Python 3.12.x.

## 3. Перевірити залежності

Залежності вже встановлено командою:

```bash
python -m pip install -r requirements.txt
```

Швидка перевірка імпортів:

```bash
python -c "import pandas, numpy, pyarrow, pinecone, sentence_transformers, rank_bm25, dotenv; print('imports ok')"
```

## 4. Додати Pinecone API key

Створити `.env` з прикладу:

```bash
cp .env.example .env
```

Відкрити `.env` і замінити `your-api-key-here` на реальний ключ:

```env
PINECONE_API_KEY=your-real-pinecone-key
```

Файл `.env` уже доданий у `.gitignore`.

## 5. Додати Kaggle credentials

На Kaggle відкрити `Account -> API -> Create New Token`.
Файл `kaggle.json` покласти сюди:

```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
```

Перевірка:

```bash
kaggle datasets list -s arxiv
```

## 6. Завантажити arXiv dataset

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

Після розпакування в корені проєкту має бути:

```text
arxiv-metadata-oai-snapshot.json
```

## 7. Підготувати parquet subset

```bash
python scripts/01_prepare_data.py
```

Результат:

```text
data/arxiv_subset.parquet
```

## 8. Згенерувати embeddings

```bash
python scripts/02_embed.py
```

Результат:

```text
embeddings/embeddings.npy
```

У консолі має бути розмірність `768` і норма першого ембеддингу близько `1.0`.

## 9. Завантажити embeddings у Pinecone

```bash
python scripts/03_load_to_pinecone.py
```

Скрипт створить індекс `arxiv-papers`, якщо його ще немає.

## 10. Запустити семантичний пошук

```bash
python scripts/04_search.py
```

## 11. Запустити chunking

```bash
python scripts/05_chunking.py
```

Скрипт створить два індекси:

```text
arxiv-chunks-fixed
arxiv-chunks-semantic
```

## 12. Запустити hybrid search

```bash
python scripts/06_hybrid_search.py
```

Після цього скопіювати фактичний консольний вивід у відповідні блоки README.

