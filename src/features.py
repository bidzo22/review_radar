"""Варіанти підготовки тексту для TF-IDF. Винесено в модуль, щоб навчання (скрипт 04)
і застосунок (src/service.py) гарантовано використовували однакову обробку."""
from src import text as T

BASELINE_VARIANTS = {
    "словоформи": lambda t: " ".join(T.preprocess(t, "raw", join_negation=False)),
    "стемінг (простий)": lambda t: " ".join(T.preprocess(t, "stem", join_negation=False)),
    "леми": lambda t: " ".join(T.preprocess(t, "lemma", join_negation=False)),
    "леми + злиття «не_»": lambda t: " ".join(T.preprocess(t, "lemma", join_negation=True)),
    "символьні n-грами": T.normalize,
}
