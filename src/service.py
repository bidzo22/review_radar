"""ReviewRadar: єдина точка входу для застосунку, API чи бота.

Завантажує всі моделі один раз і дає метод analyze(text), який повертає все, що потрібно менеджеру.
"""
import json
import pickle
from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np
import torch
from gensim.models import Word2Vec

from config import MODELS, NEGATIVE
from src import text as T
from src.aspects import SemanticSearch, tag_aspects
from src.features import BASELINE_VARIANTS
from src.quality import CharLM, clean_for_lm, nll_per_char


@dataclass
class Analysis:
    text: str
    p_negative: float
    is_negative: bool
    aspects: dict = field(default_factory=dict)
    language_score: float = 0.0          # нати на символ від мовної моделі
    suspicious_language: bool = False
    action: str = ""


class ReviewRadar:
    def __init__(self):
        bundle = joblib.load(MODELS / "sentiment_baseline.joblib")
        self.model, self.threshold = bundle["model"], bundle["threshold"]
        self.prep = BASELINE_VARIANTS[bundle["variant"]]          # та сама обробка, що при навчанні
        self.kv = Word2Vec.load(str(MODELS / "w2v_reviews_tl.model")).wv
        self.lexicon = json.load(open(MODELS / "aspect_lexicon.json", encoding="utf-8"))
        self.lm = CharLM()
        self.lm.load_state_dict(torch.load(MODELS / "char_lm.pt")["model"])
        self.lm_threshold = json.load(open(MODELS / "char_lm_threshold.json"))["threshold"]
        idx = pickle.load(open(MODELS / "search_index.pkl", "rb"))
        self.index = idx
        self.search = SemanticSearch.__new__(SemanticSearch)      # індекс уже пораховано скриптом 07
        self.search.kv, self.search.texts, self.search.matrix = self.kv, idx["texts"], idx["matrix"]

    def analyze(self, text: str) -> Analysis:
        p_neg = float(self.model.predict_proba([self.prep(text)])[0, NEGATIVE])
        lm_score = nll_per_char(self.lm, clean_for_lm(text))
        suspicious = bool(lm_score > self.lm_threshold)
        is_neg = p_neg >= self.threshold
        if suspicious:
            action = "перевірити вручну: текст не схожий на українську, модель тональності може помилятися"
        elif is_neg:
            action = "сповістити менеджера закладу"
        else:
            action = "опублікувати"
        return Analysis(text, p_neg, is_neg, tag_aspects(T.lemmas(text), self.lexicon), lm_score, suspicious, action)

    def similar(self, text: str, k=5, only_negative=False):
        mask = np.array([r <= 2 for r in self.index["rating"]]) if only_negative else None
        return [{"similarity": round(s, 3), "rating": self.index["rating"][i], "text": t}
                for s, i, t in self.search.query(text, k, mask)]


@lru_cache(maxsize=1)
def get_radar() -> ReviewRadar:
    return ReviewRadar()
