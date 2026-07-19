import sys
import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm

from config import (
    ARTICLES_PATH,
    CHUNKED_ARTICLES_PATH,
    MAX_TOKENS,
    OVERLAP_TOKENS,
    MODEL_NAME
)
from preprocessed import prepare_text_for_dense
from html_sectioning import html_to_sections, sections_to_chunks


def prepare_articles():
    """
    Полный пайплайн подготовки статей
    """
    print("=" * 60)
    print("ПОДГОТОВКА ДАННЫХ")
    print("=" * 60)
    
    print("\n1. Загрузка статей...")
    articles = pd.read_feather(ARTICLES_PATH)
    print(f"   Загружено {len(articles)} статей")
    
    print("\n2. Очистка текста...")
    articles['soft_clean'] = articles['body'].apply(prepare_text_for_dense)

    print("\n3. Загрузка токенизатора...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    print("\n4. Создание секций и чанков...")
    
    articles['sections'] = articles['soft_clean'].apply(html_to_sections)
    articles['chunks'] = articles['sections'].apply(
        lambda sections: sections_to_chunks(sections, tokenizer, MAX_TOKENS, OVERLAP_TOKENS)
    )
    
    articles['num_chunks'] = articles['chunks'].str.len()
    total_chunks = sum(articles['num_chunks'])
    
    print(f"\n5. Статистика:")
    print(f"   Всего статей: {len(articles)}")
    print(f"   Всего чанков: {total_chunks}")
    print(f"   Среднее чанков на статью: {articles['num_chunks'].mean():.2f}")
    print(f"   Максимум чанков: {articles['num_chunks'].max()}")
    print(f"   Минимум чанков: {articles['num_chunks'].min()}")
 
    articles.to_feather(CHUNKED_ARTICLES_PATH)

    
    return articles


if __name__ == "__main__":
    prepare_articles()