import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)


def resolve_model_path(model_name: str) -> str:
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


model = SentenceTransformer(resolve_model_path(MODEL_NAME))
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def encode_query(query: str) -> list[float]:
    embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return embedding.astype(float).tolist()


def print_pinecone_results(title: str, response) -> None:
    print(f"\n{title}")
    for rank, match in enumerate(response.matches, start=1):
        meta = match.metadata
        print(f"{rank}. score={match.score:.4f} | {meta['title']} ({meta['category']}, {int(meta['year'])})")
        print(f"   {meta['abstract'][:240]}...")


def pinecone_search(query: str, filter_: dict | None = None, title: str = "Результати") -> None:
    response = index.query(
        vector=encode_query(query),
        top_k=TOP_K,
        include_metadata=True,
        filter=filter_,
    )
    print_pinecone_results(title, response)


def local_metric_search(query: str) -> None:
    embeddings = np.load("embeddings/embeddings.npy")
    query_embedding = np.array(encode_query(query), dtype=np.float32)

    cosine_scores = embeddings @ query_embedding
    dot_scores = embeddings @ query_embedding
    l2_distances = np.linalg.norm(embeddings - query_embedding, axis=1)

    metric_results = {
        "cosine similarity": np.argsort(-cosine_scores)[:TOP_K],
        "dot product": np.argsort(-dot_scores)[:TOP_K],
        "L2-distance": np.argsort(l2_distances)[:TOP_K],
    }

    print("\nЛокальне порівняння метрик")
    for metric, indices in metric_results.items():
        print(f"\n{metric}")
        for rank, idx in enumerate(indices, start=1):
            row = df.iloc[idx]
            score = l2_distances[idx] if metric == "L2-distance" else cosine_scores[idx]
            print(f"{rank}. score={score:.4f} | {row['title']} ({row['category']}, {row['year']})")


def main() -> None:
    semantic_query = "teaching machines to recognize objects in pictures"
    pinecone_search(semantic_query, title="Чистий семантичний пошук")

    current_year = pd.Timestamp.today().year
    rl_query = "reinforcement learning agents policies rewards"
    pinecone_search(
        rl_query,
        filter_={"category": {"$eq": "cs.LG"}, "year": {"$gte": current_year - 5}},
        title=f"Фільтр A: reinforcement learning, cs.LG, з {current_year - 5} року",
    )
    pinecone_search(
        rl_query,
        filter_={"year": {"$lt": 2015}},
        title="Фільтр B: старіші статті до 2015 року",
    )

    print(
        "\nПорівняння фільтрів: перший запит звужує пошук до сучасних cs.LG-робіт, "
        "тому видача має бути тематично вужчою. Другий прибирає нові публікації, "
        "тож результати можуть бути менш сучасними, але показують історично релевантні роботи."
    )
    local_metric_search(semantic_query)


if __name__ == "__main__":
    main()
