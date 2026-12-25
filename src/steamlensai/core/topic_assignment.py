"""MiniLM inference. Each worker retains its own model and normalized theme vectors."""

from functools import lru_cache

import torch
import torch.nn.functional as F

from ..config.app_config import SENTENCE_TRANSFORMER_MODEL


@lru_cache(maxsize=1)
def _embedder(device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(SENTENCE_TRANSFORMER_MODEL, device=device)


def _encode(texts, device):
    return _embedder(device).encode(
        texts, convert_to_tensor=True, batch_size=64, show_progress_bar=False
    )


@lru_cache(maxsize=64)
def _theme_vectors(seeds, device):
    # Key on the actual phrases, since custom uploads can redefine the same app ID.
    vectors = _encode([phrase for group in seeds for phrase in group], device)
    groups = vectors.split([len(group) for group in seeds])
    return F.normalize(torch.stack([group.mean(dim=0) for group in groups]), dim=1)


@torch.inference_mode()
def assign_topics(reviews, seeds, use_gpu):
    device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
    themes = _theme_vectors(seeds, device)
    embeddings = F.normalize(_encode(reviews, device), dim=1)
    return (embeddings @ themes.T).argmax(dim=1).tolist()
