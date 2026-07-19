import numpy as np
from typing import List, Tuple

class ChunkIndex:
    """
    Индекс для быстрого поиска по чанкам
    """
    
    def __init__(
        self,
        chunk_texts: List[str],
        chunk_article_ids: List[str],
        embeddings: np.ndarray
    ):
        assert len(chunk_texts) == len(chunk_article_ids) == embeddings.shape[0]
        
        self.chunk_texts = chunk_texts
        self.chunk_article_ids = chunk_article_ids
        self.embeddings = embeddings
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 50
    ) -> List[Tuple[int, float]]:
        """
        Ищет top_k самых похожих чанков
        
        Args:
            query_embedding: эмбеддинг запроса
            top_k: количество чанков для возврата
            
        Returns:
            Список (индекс_чанка, оценка_сходства)
        """
        scores = self.embeddings @ query_embedding
        
        if top_k >= len(scores):
            top_idx = np.argsort(-scores)[:top_k]
        else:
            top_idx = np.argpartition(-scores, top_k)[:top_k]
            top_idx = top_idx[np.argsort(-scores[top_idx])]
        
        return [(int(i), float(scores[i])) for i in top_idx]
    
    def get_stats(self) -> dict:
        """Возвращает статистику индекса"""
        return {
            "total_chunks": len(self.chunk_texts),
            "unique_articles": len(set(self.chunk_article_ids)),
            "embedding_dim": self.embeddings.shape[1],
        }