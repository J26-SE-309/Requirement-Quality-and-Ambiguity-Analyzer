"""EXP-04 sentence embedding utilities."""
import os
from functools import lru_cache
from sentence_transformers import SentenceTransformer
import numpy as np

DEFAULT_MODEL_NAME = 'all-MiniLM-L6-v2'
MODEL_PATH_ENV = 'QUALITY_ML_SEMANTIC_MODEL_PATH'

@lru_cache(maxsize=1)
def load_embedding_model(model_name: str = DEFAULT_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(os.environ.get(MODEL_PATH_ENV) or model_name)

def calculate_similarity(text_a: str, text_b: str, model_name: str = DEFAULT_MODEL_NAME) -> float:
    if not text_a.strip() or not text_b.strip():
        raise ValueError('Both texts must be nonempty.')
    embeddings = load_embedding_model(model_name).encode([text_a, text_b], normalize_embeddings=True)
    return float(np.dot(embeddings[0], embeddings[1]))

def rank_candidates(original_text: str, interpretations: list[dict],
                    model_name: str = DEFAULT_MODEL_NAME) -> list[dict]:
    if not original_text.strip():
        raise ValueError('Original text must be nonempty.')
    if not interpretations:
        return []
    texts = [original_text] + [item['text'] for item in interpretations]
    embeddings = load_embedding_model(model_name).encode(texts, normalize_embeddings=True)
    scores = embeddings[1:] @ embeddings[0]
    result = [{**item, 'similarity': float(score)} for item, score in zip(interpretations, scores)]
    result.sort(key=lambda x: x['similarity'], reverse=True)
    for index, item in enumerate(result, 1):
        item['rank'] = index
    return result

def similarity_gap(ranked_candidates: list[dict]) -> float:
    if len(ranked_candidates) < 2:
        return 1.0
    scores = sorted((item['similarity'] for item in ranked_candidates), reverse=True)
    return max(0.0, scores[0] - scores[1])
