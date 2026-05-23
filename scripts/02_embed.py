import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "8"))
DEVICE = os.getenv("EMBED_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu")


def resolve_model_path(model_name: str) -> str:
    try:
        return snapshot_download(model_name, local_files_only=True)
    except Exception:
        return model_name


def main() -> None:
    df = pd.read_parquet(INPUT_PARQUET)
    texts = (df["title"].str.strip() + " [SEP] " + df["abstract"].str.strip()).tolist()

    print(f"Завантажено текстів: {len(texts)}")
    print(f"Модель ембеддингів: {MODEL_NAME}")
    print(f"Пристрій: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}")

    model = SentenceTransformer(resolve_model_path(MODEL_NAME), device=DEVICE)
    try:
        embeddings = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
    except RuntimeError as exc:
        if DEVICE == "mps" and "out of memory" in str(exc).lower():
            raise RuntimeError(
                "MPS не вистачило пам'яті. Перезапустіть з меншим batch size, наприклад:\n"
                "EMBED_BATCH_SIZE=4 python scripts/02_embed.py\n"
                "або повільніше, але стабільніше на CPU:\n"
                "EMBED_DEVICE=cpu EMBED_BATCH_SIZE=8 python scripts/02_embed.py"
            ) from exc
        raise

    first_norm = np.linalg.norm(embeddings[0])
    print(f"Загальна кількість оброблених текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {first_norm:.6f}")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    np.save(OUTPUT_FILE, embeddings)
    print(f"Ембеддинги збережено у {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
