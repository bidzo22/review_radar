"""Крок 5. Нейромережі: RNN vs LSTM vs Transformer, з Word2Vec-ініціалізацією і без.

Кожну конфігурацію навчаємо з трьома сідами і кешуємо результат: скрипт можна перезапускати частинами.
"""
import copy
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import Word2Vec
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS, REPORTS, SEEDS, NEGATIVE
from src import text as T
from src.neural import (Vocab, batches, embedding_matrix, RecurrentClassifier, TransformerClassifier,
                        predict_proba)

torch.set_num_threads(1)
CACHE = MODELS / "neural_runs"
CACHE.mkdir(exist_ok=True)

# ---------------- Дані: леми з запереченнями як окремими токенами (порядок слів модель бачить сама)
tok_cache = DATA_PROCESSED / "lemmas_cache.pkl"
if tok_cache.exists():
    splits = pickle.load(open(tok_cache, "rb"))
else:
    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(DATA_PROCESSED / f"{name}.csv")
        splits[name] = ([T.lemmas(r) for r in df["review"]], df["label"].tolist())
    pickle.dump(splits, open(tok_cache, "wb"))

vocab = Vocab(splits["train"][0], min_count=2)
enc = {k: [vocab.encode(t) for t in toks] for k, (toks, _) in splits.items()}
y = {k: labels for k, (_, labels) in splits.items()}
kv = Word2Vec.load(str(MODELS / "w2v_reviews_tl.model")).wv
w2v_weights, w2v_hit = embedding_matrix(vocab, kv, 100)

# Позитивних утричі більше: вага класу, щоб модель не навчилась «завжди позитив»
counts = np.bincount(y["train"])
class_weights = torch.tensor(len(y["train"]) / (2 * counts), dtype=torch.float32)

CONFIGS = {
    "LSTM, випадкові embeddings": lambda: RecurrentClassifier(len(vocab), "lstm"),
    "LSTM + Word2Vec":            lambda: RecurrentClassifier(len(vocab), "lstm", pretrained=w2v_weights),
    "RNN + Word2Vec":             lambda: RecurrentClassifier(len(vocab), "rnn", pretrained=w2v_weights),
    "Transformer + Word2Vec":     lambda: TransformerClassifier(len(vocab), pretrained=w2v_weights),
}


def f1_neg(model, split):
    p = predict_proba(model, enc[split])[:, NEGATIVE]
    return f1_score(y[split], np.where(p >= 0.5, NEGATIVE, 1), pos_label=NEGATIVE), p


def run(name, seed, max_epochs=25, patience=4):
    torch.manual_seed(seed)
    model = CONFIGS[name]()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad, history = -1, None, 0, []
    t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        for X, L, Y in batches(enc["train"], y["train"], 32, shuffle=True, generator=g):
            loss = loss_fn(model(X, L), Y)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # захист від вибуху градієнта в RNN
            opt.step()
        val_f1, _ = f1_neg(model, "val")
        history.append(round(float(val_f1), 4))
        if val_f1 > best + 1e-4:                                   # рання зупинка за val, не за test
            best, best_state, bad = val_f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    test_f1, p_test = f1_neg(model, "test")
    return model, {"val_f1_neg": round(float(best), 4), "test_f1_neg": round(float(test_f1), 4),
                   "epochs": len(history), "history": history, "sec": round(time.time() - t0, 1)}


report = {"vocab_size": len(vocab), "w2v_vocab_hit": round(w2v_hit, 4), "runs": {}}
for name in CONFIGS:
    report["runs"][name] = []
    for seed in SEEDS:
        key = f"{name}_{seed}".replace(" ", "_").replace(",", "").replace("+", "plus")
        path = CACHE / f"{key}.json"
        if path.exists():
            res = json.load(open(path))
        else:
            model, res = run(name, seed)
            json.dump(res, open(path, "w"))
            torch.save(model.state_dict(), CACHE / f"{key}.pt")
            print(name, seed, res["val_f1_neg"], res["test_f1_neg"], res["sec"], flush=True)
        report["runs"][name].append(res)

report["summary"] = {n: {"val_mean": round(float(np.mean([r["val_f1_neg"] for r in rs])), 4),
                         "test_mean": round(float(np.mean([r["test_f1_neg"] for r in rs])), 4),
                         "test_std": round(float(np.std([r["test_f1_neg"] for r in rs])), 4),
                         "sec_mean": round(float(np.mean([r["sec"] for r in rs])), 1)}
                     for n, rs in report["runs"].items()}
report["params"] = {n: sum(p.numel() for p in f().parameters()) for n, f in CONFIGS.items()}
pickle.dump(vocab, open(MODELS / "neural_vocab.pkl", "wb"))
json.dump(report, open(REPORTS / "05_neural.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for n, s in report["summary"].items():
    print(n, s, report["params"][n])
