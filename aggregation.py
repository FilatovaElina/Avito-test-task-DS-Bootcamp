from typing import Dict, List, Tuple

def aggregate_chunk_scores_to_articles(
    chunk_hits: List[Tuple[int, float]],
    chunk_article_ids: List[str],
    method: str = "max"
) -> Dict[str, float]:
    """
    Агрегирует оценки чанков в оценки статей
    
    Args:
        chunk_hits: список (индекс_чанка, оценка)
        chunk_article_ids: ID статьи для каждого чанка
        method: 'max' или 'mean'
    
    Returns:
        {article_id: оценка_статьи}
    """
    article_scores: Dict[str, float] = {}
    article_hit_counts: Dict[str, int] = {}
    
    for chunk_idx, score in chunk_hits:
        aid = chunk_article_ids[chunk_idx]
        article_hit_counts[aid] = article_hit_counts.get(aid, 0) + 1
        
        if method == "max":
            if aid not in article_scores or score > article_scores[aid]:
                article_scores[aid] = score
        elif method == "mean":
            prev = article_scores.get(aid, 0.0)
            count = article_hit_counts[aid]
            article_scores[aid] = prev + (score - prev) / count
    
    return article_scores

def get_top_k_articles(
    article_scores: Dict[str, float],
    k: int = 10
) -> List[str]:
    """
    Возвращает top-k статей по оценке
    """
    ranked = sorted(article_scores.items(), key=lambda x: -x[1])
    return [aid for aid, _ in ranked[:k]]

def filter_valid_articles(
    article_ids: List[str],
    valid_ids: set
) -> List[str]:
    """
    Фильтрует список статей, оставляя только валидные ID без дублей
    """
    seen = set()
    filtered = []
    
    for aid in article_ids:
        aid = str(aid)
        if aid in valid_ids and aid not in seen:
            filtered.append(aid)
            seen.add(aid)
    
    return filtered