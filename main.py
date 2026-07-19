import sys
import pandas as pd
from tqdm import tqdm

from config import (
    CHUNKED_ARTICLES_PATH,
    TEST_PATH,
    OUTPUT_PATH,
    TOP_K_CHUNKS,
    TOP_K_ARTICLES,
    AGGREGATION_METHOD
)
from embedder import embed_texts, embed_query
from index import ChunkIndex
from aggregation import (
    aggregate_chunk_scores_to_articles,
    get_top_k_articles,
    filter_valid_articles
)


def generate_answers():
    """
    Генерирует ответы на test.f
    """
    articles = pd.read_feather(CHUNKED_ARTICLES_PATH)
    test = pd.read_feather(TEST_PATH)

    all_chunks = []
    all_article_ids = []
    
    for idx, row in articles.iterrows():
        article_id = str(row['article_id'])
        for chunk in row['chunks']:
            all_chunks.append(chunk)
            all_article_ids.append(article_id)
    
    chunk_embeddings = embed_texts(all_chunks, prefix="passage", show_progress=True)
   
    index = ChunkIndex(all_chunks, all_article_ids, chunk_embeddings)
    stats = index.get_stats()
    print(f"   {stats}")

    valid_article_ids = set(articles["article_id"].astype(str))
    print(f"   Валидных ID: {len(valid_article_ids)}")

    rows = []
    
    for idx, row in tqdm(test.iterrows(), total=len(test), desc="Запросы"):
        query_id = row['query_id']
        query_text = row['query_text']
        
        q_emb = embed_query(query_text)
        
        hits = index.search(q_emb, top_k=TOP_K_CHUNKS)
        
    
        article_scores = aggregate_chunk_scores_to_articles(
            hits,
            all_article_ids,
            method=AGGREGATION_METHOD
        )
        
        # Топ-10 статей
        top_articles = get_top_k_articles(article_scores, k=TOP_K_ARTICLES)
        
        # Фильтрация валидных ID
        clean_top10 = filter_valid_articles(top_articles, valid_article_ids)[:TOP_K_ARTICLES]
        
        # Сохраняем результат
        rows.append({
            "query_id": query_id,
            "answer": " ".join(clean_top10)
        })
    
    print("\n6. Проверка и сохранение...")
    answer = pd.DataFrame(rows, columns=["query_id", "answer"])
    
    
    assert set(answer["query_id"]) == set(test["query_id"]), "Пропущены query_id!"
    assert answer["query_id"].is_unique, "Есть дублирующиеся query_id!"
    assert not answer["answer"].isna().any(), "Есть пустые answer!"
    
    answer.to_csv(OUTPUT_PATH, index=False)
 
    return answer


if __name__ == "__main__":
    generate_answers()