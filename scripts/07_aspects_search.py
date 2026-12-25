"""Крок 7. Словник аспектів, аналітика скарг по закладах, семантичний пошук."""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from gensim.models import Word2Vec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS, REPORTS, NEGATIVE
from src import text as T
from src.aspects import candidate_expansions, build_lexicon, tag_aspects, SemanticSearch, ASPECT_SEEDS

report = {}
kv = Word2Vec.load(str(MODELS / "w2v_reviews_tl.model")).wv
df = pd.concat([pd.read_csv(DATA_PROCESSED / f"{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
cache_path = DATA_PROCESSED / "lemmas_cache.pkl"                         # створює скрипт 05; якщо його немає — рахуємо
if cache_path.exists():
    cache = pickle.load(open(cache_path, "rb"))
    df["lemmas"] = cache["train"][0] + cache["val"][0] + cache["test"][0]
else:
    df["lemmas"] = df["review"].map(T.lemmas)

# ---------------- 1. Словник аспектів: кандидати від Word2Vec -> перевірка людиною -> робочий словник
report["candidates"] = candidate_expansions(kv)
lexicon = build_lexicon()
report["lexicon"] = lexicon
json.dump(lexicon, open(MODELS / "aspect_lexicon.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------- 2. Аналітика: про що пишуть у негативних і позитивних відгуках
df["aspects"] = df["lemmas"].map(lambda l: tag_aspects(l, lexicon))
rows = []
for label, name in [(NEGATIVE, "негатив"), (1, "позитив")]:
    part = df[df["label"] == label]
    cnt = Counter(a for asp in part["aspects"] for a in asp)
    for a in ASPECT_SEEDS:
        rows.append({"відгуки": name, "аспект": a, "частка": round(cnt[a] / len(part), 3)})
share = pd.DataFrame(rows).pivot(index="аспект", columns="відгуки", values="частка")
share["у скільки разів частіше в негативі"] = (share["негатив"] / share["позитив"]).round(2)
report["aspect_share"] = share.sort_values("у скільки разів частіше в негативі", ascending=False).reset_index().to_dict("records")
report["negatives_with_any_aspect"] = round(float((df.loc[df.label == NEGATIVE, "aspects"].map(len) > 0).mean()), 3)

# Звіт по закладах: частка негативу і головна причина скарг
by_rest = []
for rid, part in df.groupby("restaurant_id"):
    neg = part[part.label == NEGATIVE]
    top = Counter(a for asp in neg["aspects"] for a in asp).most_common(1)
    by_rest.append({"restaurant_id": int(rid), "відгуків": len(part), "негатив %": round(100 * len(neg) / len(part), 1),
                    "головна скарга": top[0][0] if top else "—",
                    "згадок у негативі %": round(100 * top[0][1] / len(neg), 1) if top else 0})
report["restaurants"] = sorted(by_rest, key=lambda r: -r["негатив %"])

# ---------------- 3. Семантичний пошук
search = SemanticSearch(kv, df["review"], df["lemmas"])
queries = ["довго чекали на замовлення", "брудний посуд і туалет", "дуже дорого за такі порції"]
report["search"] = {}
for q in queries:
    hits = search.query(q, k=5)
    q_lemmas = set(T.preprocess(q, "lemma", join_negation=False))
    report["search"][q] = [{"sim": round(s, 3), "rating": int(df.loc[i, "rating"]),
                            "shared_words": sorted(q_lemmas & set(df.loc[i, "lemmas"])), "text": t[:140]} for s, i, t in hits]
    # Той самий запит лише серед негативних відгуків: так скаргу не «перебивають» схожі за словами похвали
    hits = search.query(q, k=5, mask=(df["label"] == NEGATIVE).values)
    report["search"][q + " [лише негатив]"] = [{"sim": round(s, 3), "rating": int(df.loc[i, "rating"]),
                                                "text": t[:140]} for s, i, t in hits]
    report["search_positive_share_top5"] = report.get("search_positive_share_top5", {})
    report["search_positive_share_top5"][q] = sum(h["rating"] == 5 for h in report["search"][q]) / 5
pickle.dump({"texts": df["review"].tolist(), "restaurant_id": df["restaurant_id"].tolist(),
             "rating": df["rating"].tolist(), "matrix": search.matrix}, open(MODELS / "search_index.pkl", "wb"))

json.dump(report, open(REPORTS / "07_aspects_search.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in report.items():
    print(f"{k}: {v}\n")
