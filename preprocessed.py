import re
from typing import Optional

def remove_emojis(text: str) -> str:
    """Удаляет эмодзи из текста"""
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # эмоции
        u"\U0001F300-\U0001F5FF"  # символы и пиктограммы
        u"\U0001F680-\U0001F6FF"  # транспорт и карты
        u"\U0001F1E0-\U0001F1FF"  # флаги
        u"\U00002702-\U000027B0"  # разные
        u"\U000024C2-\U0001F251"  # разные
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)

def soft_clean(text: str) -> str:
    """
    Мягкая очистка для dense-эмбеддингов
    Сохраняет структуру, пунктуацию и цифры
    """
    if not isinstance(text, str):
        return ""
    
    # Удаляем эмодзи
    text = remove_emojis(text)
    
    # Удаляем ссылки
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # Удаляем лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    
    # НЕ удаляем HTML, пунктуацию и цифры!
    return text

def hard_clean(text: str) -> str:
    """
    Жесткая очистка для BM25
    Удаляет всё, кроме букв
    """
    if not isinstance(text, str):
        return ""
    
    # Удаляем эмодзи
    text = remove_emojis(text)
    
    # Приводим к нижнему регистру
    text = text.lower()
    
    # Удаляем HTML-теги
    text = re.sub(r'<[^>]+>', ' ', text)
    
    # Удаляем ссылки
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    
    # Удаляем пунктуацию (оставляем только буквы и пробелы)
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Удаляем цифры
    text = re.sub(r'\d+', ' ', text)
    
    # Удаляем лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def prepare_text_for_dense(text: str) -> str:
    """Подготовка текста для dense эмбеддингов"""
    return soft_clean(text)

def prepare_text_for_bm25(text: str) -> str:
    """Подготовка текста для BM25"""
    return hard_clean(text)