"""Крок 9 (власне доповнення). FastText проти Word2Vec.

Питання: у DECISIONS.md FastText названо наступним кроком, бо він будує вектор слова з його
частин і знає навіть слова, яких не було в навчанні. Чи справді це допомагає на наших відгуках?

Щоб порівняння було чесним, в обох моделей однакові дані, розмір вектора, вікно та кількість епох
(такі самі, як у скрипті 03), і кожну модель навчаємо на трьох сідах.

Запуск:  python scripts/09_compare_fasttext.py
Результат: reports/09_fasttext.json
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import FastText, Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, NEGATIVE, REPORTS, SEEDS
from src import text as T

COMMON = dict(vector_size=100, window=5, sg=1, negative=10, workers=1)
# min_n, max_n — довжина частин слова; bucket — скільки місця під них (стандартні 2 млн зайняли б ~800 МБ)
MODELS_TO_COMPARE = {
    "Word2Vec": (Word2Vec, {}),
    "FastText": (FastText, dict(min_n=3, max_n=5, bucket=200_000)),
}
# Слова з помилками або рідкісні: перевіряємо, чи знайде модель правильних «сусідів»
PROBE = ["офіціянт", "смачнющий", "обслуговуваня", "дорогуватий"]


def train_model(cls, extra, bruk, reviews, seed):
    """Передтренування на БРУК, потім дотренування на відгуках (як у скрипті 03)."""
    model = cls(bruk, min_count=5, epochs=15, seed=seed, **COMMON, **extra)
    model.min_count = 3
    model.build_vocab(reviews, update=True)
    model.train(reviews, total_examples=len(reviews), epochs=15)
    return model.wv


def doc_vectors(kv, sents):
    """Вектор відгуку = середнє векторів його слів. Для FastText `w in kv` істинне і для нових слів."""
    out = []
    for s in sents:
        vecs = [kv[w] for w in s if w in kv]
        out.append(np.mean(vecs, axis=0) if vecs else np.zeros(kv.vector_size))
    return np.stack(out)


def f1_negative(kv, train_sents, y_train, sents, y):
    scaler = StandardScaler().fit(doc_vectors(kv, train_sents))
    clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
    clf.fit(scaler.transform(doc_vectors(kv, train_sents)), y_train)
    pred = clf.predict(scaler.transform(doc_vectors(kv, sents)))
    return f1_score(y, pred, pos_label=NEGATIVE)


def coverage(kv, sents):
    """Частка слів, для яких модель може дати вектор."""
    words = [w for s in sents for w in s]
    return sum(w in kv for w in words) / len(words)


def main():
    data = {n: pd.read_csv(DATA_PROCESSED / f"{n}.csv") for n in ("train", "val", "test")}
    sents = {n: [T.lemmas(r) for r in d["review"]] for n, d in data.items()}
    with open(DATA_PROCESSED / "bruk_sentences.pkl", "rb") as f:
        bruk = pickle.load(f)["lemmas"]

    report = {}
    for name, (cls, extra) in MODELS_TO_COMPARE.items():
        f1 = {"val": [], "test": []}
        start = time.time()
        for seed in SEEDS:
            kv = train_model(cls, extra, bruk, sents["train"], seed)
            for part in f1:
                f1[part].append(f1_negative(kv, sents["train"], data["train"]["label"],
                                            sents[part], data[part]["label"]))
            print(f"{name}, сід {seed}: F1 val {f1['val'][-1]:.3f}, test {f1['test'][-1]:.3f}", flush=True)
        report[name] = {
            "coverage_val": round(coverage(kv, sents["val"]), 4),
            "f1_val_mean": round(float(np.mean(f1["val"])), 4),
            "f1_val_std": round(float(np.std(f1["val"])), 4),
            "f1_test_mean": round(float(np.mean(f1["test"])), 4),
            "f1_test_std": round(float(np.std(f1["test"])), 4),
            "seconds_per_run": round((time.time() - start) / len(SEEDS), 1),
            "neighbors": {w: [x for x, _ in kv.most_similar(w, topn=5)] if w in kv else None for w in PROBE},
        }

    with open(REPORTS / "09_fasttext.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)

    print("\nмодель    | покриття val | F1 val          | F1 test         | с на запуск")
    for name, r in report.items():
        print(f"{name:9} | {r['coverage_val']:12.1%} | {r['f1_val_mean']:.3f} ± {r['f1_val_std']:.3f}   | "
              f"{r['f1_test_mean']:.3f} ± {r['f1_test_std']:.3f}   | {r['seconds_per_run']}")
    print("\nНайближчі слова до слів, яких модель могла не бачити:")
    for w in PROBE:
        for name, r in report.items():
            print(f"  {w} [{name}]: {', '.join(r['neighbors'][w]) if r['neighbors'][w] else 'слова немає у словнику'}")


if __name__ == "__main__":
    main()
