from pathlib import Path

# Пути к данным
BASE_DIR = Path("D:/avito_test")
DATA_DIR = BASE_DIR / "data"

# Пути к файлам
ARTICLES_PATH = DATA_DIR / "articles.f"
TEST_PATH = DATA_DIR / "test.f"
CALIBRATION_PATH = DATA_DIR / "calibration.f"
CHUNKED_ARTICLES_PATH = DATA_DIR / "articles_chunked.f"
OUTPUT_PATH = BASE_DIR / "answer.csv"

# Параметры модели
MODEL_NAME = "intfloat/multilingual-e5-base"

# Параметры чанкинга
MAX_TOKENS = 350
OVERLAP_TOKENS = 50

# Параметры поиска
TOP_K_CHUNKS = 30
TOP_K_ARTICLES = 10
BATCH_SIZE = 32

# Метод агрегации: "max" или "mean"
AGGREGATION_METHOD = "max"

# Создаем директорию для данных, если ее нет
DATA_DIR.mkdir(parents=True, exist_ok=True)