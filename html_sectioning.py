from bs4 import BeautifulSoup, Tag
from typing import List, Dict

def html_to_sections(html: str) -> List[Dict]:
    """
    Разбивает HTML на секции с заголовками
    
    Args:
        html: HTML-текст статьи
        
    Returns:
        Список секций вида:
        {"heading_path": ["Заголовок1", "Заголовок2"], "text": "текст"}
    """
    soup = BeautifulSoup(html, "html.parser")
    sections = []
    heading_stack = []  # [(level, text)]
    buffer = []

    def flush_current():
        if buffer:
            sections.append({
                "heading_path": [h[1] for h in heading_stack],
                "text": " ".join(buffer).strip()
            })

    def handle_tabset(tabset_div):
        """Обработка вкладок"""
        labels = tabset_div.find_all("label", class_="tab-label")
        contents = []
        for label in labels:
            tab_name = label.get_text(strip=True)
            content_block = label.find_next_sibling(["div", "p"])
            tab_text = content_block.get_text(" ", strip=True) if content_block else ""
            if tab_text:
                contents.append(f"[{tab_name}] {tab_text}")
        return " ".join(contents)

    def handle_spoiler(spoiler_div):
        """Обработка спойлеров"""
        title_el = spoiler_div.find(class_="spoiler-title")
        content_el = spoiler_div.find(class_="spoiler-content")
        title = title_el.get_text(" ", strip=True) if title_el else ""
        content = content_el.get_text(" ", strip=True) if content_el else ""
        return f"{title}. {content}" if title else content

    def handle_table(table):
        """Обработка таблиц"""
        rows = table.find_all("tr")
        if not rows:
            return ""
        headers = [th.get_text(" ", strip=True) for th in rows[0].find_all(["th", "td"])]
        lines = []
        for row in rows[1:]:
            cells = [td.get_text(" ", strip=True) for td in row.find_all("td")]
            if not cells:
                continue
            pairs = [f"{h}: {c}" for h, c in zip(headers, cells) if c]
            lines.append("; ".join(pairs))
        return " | ".join(lines)

    # Основной цикл
    for el in soup.descendants:
        if not isinstance(el, Tag):
            continue
        
        # Заголовки
        if el.name in ("h1", "h2", "h3", "h4", "headline"):
            text = el.get_text(" ", strip=True)
            if not text:
                continue
            
            level = int(el.name[1]) if el.name.startswith("h") and el.name[1].isdigit() else 2
            flush_current()
            buffer = []
            heading_stack = [h for h in heading_stack if h[0] < level]
            heading_stack.append((level, text))
            continue
        
        # Специальные элементы
        if el.name == "div" and "tabset" in (el.get("class") or []):
            buffer.append(handle_tabset(el))
            continue
        
        if el.name == "div" and "spoiler" in (el.get("class") or []):
            buffer.append(handle_spoiler(el))
            continue
        
        if el.name == "table":
            buffer.append(handle_table(el))
            continue
        
        # Параграфы и списки
        if el.name in ("p", "li") and el.find_parent(class_="spoiler") is None \
                and el.find_parent(class_="tabset") is None:
            # Пропускаем, если внутри есть вложенные теги (избегаем дублей)
            if el.find(["p", "li", "ol", "ul"]):
                continue
            text = el.get_text(" ", strip=True)
            if text:
                buffer.append(text)

    flush_current()
    return sections

def sections_to_chunks(
    sections: List[Dict],
    tokenizer,
    max_tokens: int = 350,
    overlap_tokens: int = 50
) -> List[str]:
    """
    Преобразует секции в чанки с учетом лимита токенов
    
    Args:
        sections: список секций
        tokenizer: токенизатор модели
        max_tokens: максимальное количество токенов
        overlap_tokens: перекрытие между чанками
        
    Returns:
        Список чанков
    """
    chunks = []
    
    for sec in sections:
        prefix = " / ".join(sec["heading_path"])
        full_text = f"{prefix}. {sec['text']}" if prefix else sec["text"]
        n_tokens = len(tokenizer.encode(full_text, add_special_tokens=False))
        
        if n_tokens <= max_tokens:
            chunks.append(full_text)
        else:
            # Длинная секция -> режем на подчанки
            tokens = tokenizer.encode(sec["text"], add_special_tokens=False)
            step = max_tokens - overlap_tokens
            for i in range(0, len(tokens), step):
                piece = tokenizer.decode(tokens[i:i + max_tokens])
                chunks.append(f"{prefix}. {piece}" if prefix else piece)
    
    return chunks