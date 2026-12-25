"""Крок 6. Мовна модель символів на БРУК -> фільтр якості відгуків.

Чому LSTM, а не n-грами: порівнюємо обидва на тих самих даних (див. звіт).
Чому навчаємо на БРУК, а не на відгуках: модель має знати «нормальну» українську, а не
вивчити як норму саме ті російські й транслітеровані відгуки, які ми хочемо знайти.
Навчання йде частинами з контрольними точками, тож скрипт можна запускати кілька разів.
"""
import json
import pickle
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS, REPORTS, SEED
from src import text as T
from src.quality import CharLM, CharBigram, clean_for_lm, encode, nll_per_char

torch.set_num_threads(1)
TOTAL_STEPS, CHUNK, BATCH, TIME_BUDGET = 3000, 128, 64, 240


bruk = pickle.load(open(DATA_PROCESSED / "bruk_sentences.pkl", "rb"))["tokens"]
random.Random(SEED).shuffle(bruk)
held_out = [clean_for_lm(" ".join(s)) for s in bruk[:2000]]
corpus = " ".join(clean_for_lm(" ".join(s)) for s in bruk[2000:])
data = torch.tensor(encode(corpus)[1:])

ckpt_path = MODELS / "char_lm.pt"
model = CharLM()
opt = torch.optim.Adam(model.parameters(), lr=3e-3)
step, losses = 0, []
if ckpt_path.exists():
    ck = torch.load(ckpt_path)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step, losses = ck["step"], ck["losses"]

g = torch.Generator().manual_seed(SEED + step)          # різні шматки тексту після кожного продовження
t0 = time.time()
while step < TOTAL_STEPS and time.time() - t0 < TIME_BUDGET:
    model.train()
    starts = torch.randint(0, len(data) - CHUNK - 1, (BATCH,), generator=g)
    x = torch.stack([data[s:s + CHUNK] for s in starts])
    yy = torch.stack([data[s + 1:s + CHUNK + 1] for s in starts])
    loss = nn.functional.cross_entropy(model(x).reshape(-1, model.head.out_features), yy.reshape(-1))
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    step += 1
    if step % 100 == 0:
        losses.append(round(loss.item(), 4))
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "losses": losses}, ckpt_path)
print("кроків навчання:", step, "з", TOTAL_STEPS, "останній loss:", losses[-1:] if losses else None)
if step < TOTAL_STEPS:
    sys.exit("Навчання не завершене — запустіть скрипт ще раз, він продовжить з контрольної точки.")

# ---------------- Оцінка
report = {"train_steps": step, "loss_curve": losses, "corpus_chars": len(corpus)}
bigram = CharBigram([corpus[i:i + 5000] for i in range(0, len(corpus), 5000)])

reviews = pd.concat([pd.read_csv(DATA_PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
reviews["clean"] = reviews["review"].map(clean_for_lm)
reviews = reviews[reviews["clean"].str.len() >= 20].copy()
reviews["nll_lstm"] = reviews["clean"].map(lambda t: nll_per_char(model, t))
reviews["nll_bigram"] = reviews["clean"].map(bigram.nll_per_char)

held = [t for t in held_out if len(t) >= 20]
report["heldout_bruk_nll"] = {"lstm": round(float(np.mean([nll_per_char(model, t) for t in held])), 4),
                              "bigram": round(float(np.mean([bigram.nll_per_char(t) for t in held])), 4)}
report["reviews_nll_median"] = {"lstm": round(float(reviews["nll_lstm"].median()), 4),
                                "bigram": round(float(reviews["nll_bigram"].median()), 4)}

# Проксі-мітка «не українською»: літери ы/э/ъ/ё або часті російські слова. Мітка неідеальна, але дає перевірку.
RU_WORDS = r"\b(?:что|очень|это|как|было|вкусно|все|мы|но|были)\b"
reviews["is_ru"] = reviews["review"].str.contains("[ыэъё]", case=False) | reviews["review"].str.lower().str.contains(RU_WORDS)
report["ru_proxy_count"] = int(reviews["is_ru"].sum())
report["auc_detect_ru"] = {"lstm": round(roc_auc_score(reviews["is_ru"], reviews["nll_lstm"]), 4),
                           "bigram": round(roc_auc_score(reviews["is_ru"], reviews["nll_bigram"]), 4)}

# Поріг: відгук підозрілий, якщо модель здивована більше, ніж на 99% відгуків без російських ознак
report["filter"] = {}
for m in ["lstm", "bigram"]:
    thr = float(reviews.loc[~reviews["is_ru"], f"nll_{m}"].quantile(0.99))
    flag = reviews[f"nll_{m}"] > thr
    report["filter"][m] = {"threshold": round(thr, 4), "flagged": int(flag.sum()),
                           "precision_vs_proxy": round(float(reviews.loc[flag, "is_ru"].mean()), 4),
                           "recall_vs_proxy": round(float(flag[reviews["is_ru"]].mean()), 4)}
report["most_suspicious_lstm"] = reviews.sort_values("nll_lstm", ascending=False)[["nll_lstm", "review"]].head(6) \
    .assign(review=lambda d: d["review"].str[:110]).round(3).values.tolist()
# Серед «хибних тривог» бувають російські тексти без ы/э/ъ/ё — проксі-мітка їх не бачить
flag_l = reviews["nll_lstm"] > report["filter"]["lstm"]["threshold"]
report["flagged_not_in_proxy"] = reviews.loc[flag_l & ~reviews["is_ru"], "review"].str[:90].head(8).tolist()
threshold = report["filter"]["lstm"]["threshold"]
# Рішення для продукту: LSTM. AUC у моделей однаковий, але на робочому порозі LSTM
# знаходить більше неукраїнських відгуків за ту саму кількість хибних тривог (див. filter у звіті)
json.dump({"threshold": threshold}, open(MODELS / "char_lm_threshold.json", "w"))
json.dump(report, open(REPORTS / "06_quality_lm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in report.items():
    print(f"{k}: {v}")
