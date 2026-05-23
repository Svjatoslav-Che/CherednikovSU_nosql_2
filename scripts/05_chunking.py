import os
import re
import time

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
import torch
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
BATCH_SIZE = 200
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "8"))
DEVICE = os.getenv("EMBED_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])


def resolve_model_path(model_name: str) -> str:
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


model = SentenceTransformer(resolve_model_path(MODEL_NAME), device=DEVICE)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def ensure_index(index_name: str) -> None:
    if index_name not in pc.list_indexes().names():
        print(f"Створюємо індекс {index_name}")
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    while not pc.describe_index(index_name).status["ready"]:
        print(f"Очікуємо готовність {index_name}...")
        time.sleep(5)


def fixed_size_chunks(text: str, chunk_words: int = 120, overlap: int = 30) -> list[str]:
    words = text.split()
    if len(words) <= chunk_words:
        return [" ".join(words)]

    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = words[start : start + chunk_words]
        if chunk:
            chunks.append(" ".join(chunk))
        if start + chunk_words >= len(words):
            break
    return chunks


def sentence_split(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def semantic_chunks(text: str, max_words: int = 120, overlap_sentences: int = 1) -> list[str]:
    sentences = sentence_split(text)
    chunks = []
    current = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if current and current_words + sentence_words > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            current_words = sum(len(item.split()) for item in current)
        current.append(sentence)
        current_words += sentence_words

    if current:
        chunks.append(" ".join(current))
    return chunks


def build_chunk_records(strategy: str) -> list[dict]:
    longest = df.assign(abstract_words=df["abstract"].str.split().str.len()).nlargest(30, "abstract_words")
    records = []

    for _, row in longest.iterrows():
        chunks = fixed_size_chunks(row["abstract"]) if strategy == "fixed" else semantic_chunks(row["abstract"])
        for chunk_number, chunk in enumerate(chunks):
            records.append(
                {
                    "id": f"{strategy}_{row.name}_{chunk_number}",
                    "text": f"{row['title']} [SEP] {chunk}",
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "chunk_text": chunk[:1000],
                        "chunk_number": int(chunk_number),
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                    },
                }
            )
    return records


def upload_chunks(index_name: str, records: list[dict]) -> None:
    index = pc.Index(index_name)
    texts = [record["text"] for record in records]
    embeddings = model.encode(
        texts,
        batch_size=EMBED_BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    for start in tqdm(range(0, len(records), BATCH_SIZE), desc=f"Upsert {index_name}"):
        end = min(start + BATCH_SIZE, len(records))
        vectors = [
            {
                "id": records[i]["id"],
                "values": embeddings[i].astype(float).tolist(),
                "metadata": records[i]["metadata"],
            }
            for i in range(start, end)
        ]
        index.upsert(vectors=vectors)

    stats = index.describe_index_stats()
    print(f"{index_name}: {stats.total_vector_count} векторів")


def search_chunks(query: str, index_name: str) -> None:
    index = pc.Index(index_name)
    query_vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(float).tolist()
    response = index.query(vector=query_vector, top_k=5, include_metadata=True)

    print(f"\nЗапит: {query}")
    print(f"Індекс: {index_name}")
    for rank, match in enumerate(response.matches, start=1):
        meta = match.metadata
        print(f"{rank}. score={match.score:.4f} | {meta['title']} | chunk {int(meta['chunk_number'])}")
        print(f"   {meta['chunk_text'][:260]}...")


def main() -> None:
    fixed_records = build_chunk_records("fixed")
    semantic_records = build_chunk_records("semantic")
    print(f"Fixed-size chunks: {len(fixed_records)}")
    print(f"Semantic chunks: {len(semantic_records)}")

    for index_name, records in ((FIXED_INDEX, fixed_records), (SEMANTIC_INDEX, semantic_records)):
        ensure_index(index_name)
        upload_chunks(index_name, records)

    test_queries = [
        "neural networks for image recognition",
        "probabilistic models for physical systems",
        "learning representations from scientific documents",
    ]
    for query in test_queries:
        search_chunks(query, FIXED_INDEX)
        search_chunks(query, SEMANTIC_INDEX)


if __name__ == "__main__":
    main()
