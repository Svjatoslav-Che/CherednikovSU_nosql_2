import os
import re

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10
RRF_K = 60

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)


def resolve_model_path(model_name: str) -> str:
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


model = SentenceTransformer(resolve_model_path(MODEL_NAME))
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


corpus = (df["title"].fillna("") + " " + df["abstract"].fillna("") + " " + df["authors"].fillna("")).tolist()
tokenized_corpus = [tokenize(text) for text in corpus]
bm25 = BM25Okapi(tokenized_corpus)


def encode_query(query: str) -> list[float]:
    return model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0].astype(float).tolist()


def bm25_search(query: str, top_k: int = TOP_K) -> list[dict]:
    scores = bm25.get_scores(tokenize(query))
    indices = np.argsort(-scores)[:top_k]
    return [{"doc_id": int(idx), "score": float(scores[idx])} for idx in indices]


def vector_search(query: str, top_k: int = TOP_K) -> list[dict]:
    response = index.query(vector=encode_query(query), top_k=top_k, include_metadata=True)
    results = []
    for match in response.matches:
        doc_id = int(match.id.replace("paper_", ""))
        results.append({"doc_id": doc_id, "score": float(match.score)})
    return results


def reciprocal_rank_fusion(rankings: list[list[dict]], k: int = RRF_K, top_k: int = 5) -> list[dict]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            doc_id = item["doc_id"]
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)

    return [
        {"doc_id": doc_id, "rrf_score": score}
        for doc_id, score in sorted(fused.items(), key=lambda item: item[1], reverse=True)[:top_k]
    ]


def print_results(title: str, results: list[dict], score_key: str) -> None:
    print(f"\n{title}")
    for rank, item in enumerate(results[:5], start=1):
        row = df.iloc[item["doc_id"]]
        print(f"{rank}. {score_key}={item[score_key]:.4f} | {row['title']} ({row['category']}, {row['year']})")
        print(f"   authors: {row['authors'][:160]}")


def hybrid_search(query: str) -> None:
    bm25_results = bm25_search(query)
    vector_results = vector_search(query)
    hybrid_results = reciprocal_rank_fusion([bm25_results, vector_results], k=RRF_K, top_k=5)

    print(f"\n{'=' * 80}\nЗапит: {query}")
    print_results("BM25 top-5", bm25_results, "score")
    print_results("Vector top-5", vector_results, "score")
    print_results(f"Hybrid RRF top-5 (k={RRF_K})", hybrid_results, "rrf_score")


def main() -> None:
    queries = [
        "BERT fine-tuning",
        "Yann LeCun convolutional networks",
        "making computers understand human emotions from text",
    ]
    for query in queries:
        hybrid_search(query)


if __name__ == "__main__":
    main()
