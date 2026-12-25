"""Єдине місце для шляхів і налаштувань.

Чому окремий файл: скрипти, застосунок і тести мають брати шляхи та сіди звідси,
а не прописувати їх кожен сам. Інакше після зміни папки половина коду зламається.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
for _p in (DATA_RAW, DATA_PROCESSED, MODELS, REPORTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)

# Джерела даних (завантажуються скриптом 01, у репозиторій не кладемо)
REVIEWS_URL = "https://raw.githubusercontent.com/Andrew-Chrom/SentimentAnalysis/main/csv/reviews.csv"
BRUK_ZIP_URL = "https://codeload.github.com/brown-uk/corpus/zip/refs/heads/master"

SEED = 42
SEEDS = [0, 1, 2]          # нейромережі перевіряємо на трьох сідах: один запуск може бути випадково вдалим

# Оцінки 1–2 -> негатив, 5 -> позитив. Оцінок 3–4 у даних немає (див. DECISIONS.md)
NEGATIVE, POSITIVE = 0, 1
MIN_REVIEW_CHARS = 20
