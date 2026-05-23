import os
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200
METRIC = "cosine"


def wait_until_ready(pc: Pinecone, index_name: str) -> None:
    while True:
        description = pc.describe_index(index_name)
        if description.status["ready"]:
            return
        print("Очікуємо готовність індексу Pinecone...")
        time.sleep(5)


def ensure_index(pc: Pinecone) -> None:
    if INDEX_NAME not in pc.list_indexes().names():
        print(f"Створюємо індекс {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=VECTOR_DIM,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    else:
        print(f"Індекс {INDEX_NAME} вже існує")
    wait_until_ready(pc, INDEX_NAME)


def build_vector(row: pd.Series, embedding: np.ndarray, position: int) -> dict:
    return {
        "id": f"paper_{position}",
        "values": embedding.astype(float).tolist(),
        "metadata": {
            "arxiv_id": str(row["id"]),
            "title": str(row["title"]),
            "abstract": str(row["abstract"])[:500],
            "authors": str(row["authors"])[:200],
            "year": int(row["year"]),
            "category": str(row["category"]),
        },
    }


def main() -> None:
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    ensure_index(pc)
    index = pc.Index(INDEX_NAME)

    df = pd.read_parquet(INPUT_PARQUET).reset_index(drop=True)
    embeddings = np.load(INPUT_EMBEDDINGS)

    if len(df) != len(embeddings):
        raise ValueError(f"Кількість рядків ({len(df)}) не збігається з кількістю ембеддингів ({len(embeddings)})")
    if embeddings.shape[1] != VECTOR_DIM:
        raise ValueError(f"Очікувана розмірність {VECTOR_DIM}, отримано {embeddings.shape[1]}")

    print(f"Завантажуємо {len(df)} векторів у {INDEX_NAME}")
    for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Upsert у Pinecone"):
        end = min(start + BATCH_SIZE, len(df))
        vectors = [build_vector(df.iloc[i], embeddings[i], i) for i in range(start, end)]
        index.upsert(vectors=vectors)

    stats = index.describe_index_stats()
    print(f"Загальна кількість векторів в індексі: {stats.total_vector_count}")


if __name__ == "__main__":
    main()
