"""Крок 4. Базова модель: TF-IDF + логістична регресія. Вибір обробки тексту та порогу.

Чому починаємо з простої моделі: вона навчається за секунди, пояснює свої рішення (ваги слів)
і задає планку. Нейромережа з кроку 5 має сенс, лише якщо цю планку перевищить.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix, f1_score, make_scorer,
                             precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS, REPORTS, SEED, SEEDS, NEGATIVE
from src import text as T
from src.features import BASELINE_VARIANTS

report = {}
train = pd.read_csv(DATA_PROCESSED / "train.csv")
val = pd.read_csv(DATA_PROCESSED / "val.csv")
test = pd.read_csv(DATA_PROCESSED / "test.csv")

# Головна метрика — F1 для НЕГАТИВНИХ відгуків. Позитивних утричі більше, тому accuracy
# виглядала б добре навіть у моделі, яка пропускає половину скарг.
f1_neg = make_scorer(f1_score, pos_label=NEGATIVE)


def word_model():
    # token_pattern=\S+ — токени вже підготовлені функцією preprocess, повторно не ділимо
    return make_pipeline(TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=5, max_iter=3000, class_weight="balanced"))


def char_model():
    # Символьні n-грами стійкі до відмінків і помилок: «смачно», «смачнюче», «смачноо» мають спільні шматки
    return make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=5, max_iter=3000, class_weight="balanced"))


CHAR_VARIANTS = {"символьні n-грами"}
VARIANTS = {name: (char_model if name in CHAR_VARIANTS else word_model, prep)
            for name, prep in BASELINE_VARIANTS.items()}

# ---------------- 1. Вибір варіанту: 5-fold CV × 3 сіди тільки на train
report["cv_f1_neg"] = {}
prepared = {}
for name, (factory, prep) in VARIANTS.items():
    X = [prep(t) for t in train["review"]]
    prepared[name] = prep
    scores = []
    for s in SEEDS:
        cv = StratifiedKFold(5, shuffle=True, random_state=s)
        scores += list(cross_val_score(factory(), X, train["label"], cv=cv, scoring=f1_neg))
    report["cv_f1_neg"][name] = [round(float(np.mean(scores)), 4), round(float(np.std(scores)), 4)]
    print(name, report["cv_f1_neg"][name], flush=True)

best = max(report["cv_f1_neg"], key=lambda k: report["cv_f1_neg"][k][0])
report["chosen_variant"] = best
factory, prep = VARIANTS[best]

# ---------------- 2. Навчання на train і вибір порогу на val
model = factory().fit([prep(t) for t in train["review"]], train["label"])
p_neg_val = model.predict_proba([prep(t) for t in val["review"]])[:, NEGATIVE]

# Бізнес-правило: менеджер має побачити щонайменше 90% негативних відгуків.
# Серед порогів, що це гарантують на val, беремо той, що дає найменше хибних тривог.
prec, rec, thr = precision_recall_curve(val["label"] == NEGATIVE, p_neg_val)
ok = np.where(rec[:-1] >= 0.90)[0]
threshold = float(thr[ok[-1]])
report["threshold"] = round(threshold, 4)
report["val_at_threshold"] = {"precision_neg": round(float(prec[ok[-1]]), 4), "recall_neg": round(float(rec[ok[-1]]), 4)}

# ---------------- 3. Фінальна перевірка на test (один раз)
full_train = pd.concat([train, val])                      # після вибору всіх параметрів вчимося на train+val
final = factory().fit([prep(t) for t in full_train["review"]], full_train["label"])
p_neg_test = final.predict_proba([prep(t) for t in test["review"]])[:, NEGATIVE]
pred = np.where(p_neg_test >= threshold, NEGATIVE, 1)
report["test_report"] = classification_report(test["label"], pred, target_names=["негатив", "позитив"], output_dict=True)
report["test_confusion"] = confusion_matrix(test["label"], pred).tolist()
report["test_f1_neg_default_0.5"] = round(f1_score(test["label"], (p_neg_test < 0.5).astype(int), pos_label=NEGATIVE), 4)

# Помилки, які варто показати замовнику
test = test.assign(p_neg=p_neg_test, pred=pred)
fn = test[(test.label == NEGATIVE) & (test.pred != NEGATIVE)].sort_values("p_neg")
fp = test[(test.label != NEGATIVE) & (test.pred == NEGATIVE)].sort_values("p_neg", ascending=False)
report["missed_negatives"] = fn[["rating", "p_neg", "review"]].head(4).round(3).astype(str).values.tolist()
report["false_alarms"] = fp[["rating", "p_neg", "review"]].head(4).round(3).astype(str).values.tolist()

# Пояснюваність: які ознаки штовхають до негативу (для слів — зрозуміло менеджеру)
vec, clf = final.steps[0][1], final.steps[1][1]
names = np.array(vec.get_feature_names_out())
coef = clf.coef_[0]                                       # >0 -> позитив, <0 -> негатив
report["top_negative_features"] = names[np.argsort(coef)[:20]].tolist()
report["top_positive_features"] = names[np.argsort(coef)[-20:][::-1]].tolist()

joblib.dump({"model": final, "variant": best, "threshold": threshold}, MODELS / "sentiment_baseline.joblib")
json.dump(report, open(REPORTS / "04_baseline.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k in ["cv_f1_neg", "chosen_variant", "threshold", "val_at_threshold", "test_confusion", "test_f1_neg_default_0.5",
          "top_negative_features", "top_positive_features"]:
    print(f"{k}: {report[k]}")
print("test f1 neg:", report["test_report"]["негатив"])
