import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Optional

from config import MODEL_NAME, BATCH_SIZE

_model = None

def get_model() -> SentenceTransformer:
    """Загружает модель (один раз)"""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model

def embed_texts(
    texts: List[str],
    prefix: str = "passage",
    batch_size: int = BATCH_SIZE,
    show_progress: bool = True
) -> np.ndarray:
    """
    Создает эмбеддинги для текстов
    
    Args:
        texts: список текстов (чанков)
        prefix: 'passage' для чанков, 'query' для запросов
        batch_size: размер батча
        show_progress: показывать прогресс
        
    Returns:
        Массив эмбеддингов (n_texts × 768)
    """
    model = get_model()
    prefixed = [f"{prefix}: {t}" for t in texts]
    embeddings = model.encode(
        prefixed,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return embeddings

def embed_query(text: str) -> np.ndarray:
    """Создает эмбеддинг для запроса"""
    model = get_model()
    return model.encode(
        f"query: {text}",
        normalize_embeddings=True,
        convert_to_numpy=True
    )