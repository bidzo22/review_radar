"""Крок 8. Збирає reports/REPORT.md і графіки з JSON-звітів попередніх кроків.

Чому звіт генерується, а не пишеться вручну: числа в документі завжди збігаються з останнім запуском.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import REPORTS, FIGURES


def load(name):
    return json.load(open(REPORTS / name, encoding="utf-8"))


D, E, B, N, Q, A = (load(f) for f in ["01_data_report.json", "03_embeddings.json", "04_baseline.json",
                                      "05_neural.json", "06_quality_lm.json", "07_aspects_search.json"])


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------- Графіки
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
names = ["TF-IDF + LogReg"] + list(N["summary"])
vals = [B["test_f1_neg_default_0.5"]] + [s["test_mean"] for s in N["summary"].values()]
errs = [0] + [s["test_std"] for s in N["summary"].values()]
ax[0].barh(names[::-1], vals[::-1], xerr=errs[::-1], color=["#8a9bab"] * 4 + ["#0b6e69"], capsize=3)
for k, (v, e) in enumerate(zip(vals[::-1], errs[::-1])):
    ax[0].text(v + e + 0.002, k, f"{v:.3f}", va="center", fontsize=9)
ax[0].set_xlim(0.85, 0.96); ax[0].set_title("F1 негативу на test (поріг 0,5)")

share = A["aspect_share"]
ax[1].barh([r["аспект"] for r in share][::-1], [r["у скільки разів частіше в негативі"] for r in share][::-1], color="#c9822b")
ax[1].axvline(1, color="gray", ls="--"); ax[1].set_title("Аспект у негативі частіше, ніж у позитиві (разів)")

ax[2].plot([100 * (i + 1) for i in range(len(Q["loss_curve"]))], Q["loss_curve"], color="#0b6e69")
ax[2].set_xlabel("крок навчання"); ax[2].set_ylabel("нат/символ"); ax[2].set_title("Символьна LSTM на БРУК")
ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(FIGURES / "summary.png", dpi=110)

# ---------------- Текст звіту
neg = B["test_report"]["негатив"]
cm = B["test_confusion"]
md = f"""# ReviewRadar — звіт про експерименти

Згенеровано скриптом `scripts/08_make_report.py` з файлів `reports/*.json`.

![summary](figures/summary.png)

## 1. Дані

- Відгуків після очищення: **{sum(D['label_counts'].values())}** (сирих рядків {D['raw_rows']}, прибрано дублікатів: {D['duplicates_removed']}), закладів: {D['n_restaurants']}.
- Оцінки: {D['rating_counts']}. Негатив (1–2 зірки) — {D['label_counts']['0']}, позитив (5 зірок) — {D['label_counts']['1']}.
- Розбиття train / val / test: {D['train_size']} / {D['val_size']} / {D['test_size']}, частка негативу {D['train_neg_share']} / {D['val_neg_share']} / {D['test_neg_share']}.
- Відгуки з російськими літерами: {D['share_with_ru_letters']:.1%}; зі змішаними алфавітами: {D['share_with_mixed_words']:.1%}.
- Корпус БРУК: {D['bruk_sentences']} речень, {D['bruk_words']} слів. Точність лематизатора pymorphy3 на ручній розмітці БРУК: **{D['lemmatizer_accuracy_bruk']:.1%}**.
- Слова відгуків, відомі словнику pymorphy3: {D['review_tokens_known_to_dictionary']:.1%}. Найчастіші невідомі: {', '.join(w for w, _ in D['top_unknown_review_words'][:10])}.

## 2. Embeddings (Word2Vec skip-gram, 100 вимірів)

{table(["модель", "словник", "покриття слів val", "F1 негативу (середній вектор + LogReg, val)"],
       [[n, E['vocab'][n], f"{E['val_coverage'][n]:.1%}", E['downstream_f1_neg_val'][n]] for n in E['vocab']])}

Сусіди слова «атмосфера» в моделі на БРУК: {', '.join(E['neighbors']['БРУК']['атмосфера'][:4])} — фізична атмосфера Землі.
Після дотренування на відгуках: {', '.join(E['neighbors']['БРУК → відгуки']['атмосфера'][:4])}.

## 3. Класифікатор тональності (TF-IDF + логістична регресія)

5-fold CV × 3 сіди на train, F1 негативу:

{table(["підготовка тексту", "F1 (середнє ± std)"], [[k, f"{v[0]:.3f} ± {v[1]:.3f}"] for k, v in B['cv_f1_neg'].items()])}

Обрано: **{B['chosen_variant']}**. Поріг {B['threshold']:.2f} підібрано на val за правилом «recall негативу ≥ 90%»
(на val: precision {B['val_at_threshold']['precision_neg']:.3f}, recall {B['val_at_threshold']['recall_neg']:.3f}).

**Test:** precision {neg['precision']:.3f}, recall {neg['recall']:.3f}, F1 **{neg['f1-score']:.3f}**.
Матриця помилок: знайдено {cm[0][0]} зі {cm[0][0] + cm[0][1]} негативних, пропущено {cm[0][1]}, хибних тривог {cm[1][0]}.

Найсильніші ознаки негативу: {', '.join(B['top_negative_features'][:12])}.

## 4. Нейромережі (3 сіди, поріг 0,5)

{table(["модель", "параметрів", "F1 val", "F1 test", "с на запуск"],
       [[k, N['params'][k], v['val_mean'], f"{v['test_mean']:.3f} ± {v['test_std']:.3f}", v['sec_mean']] for k, v in N['summary'].items()]
       + [["TF-IDF + LogReg", "—", "—", B['test_f1_neg_default_0.5'], "<1"]])}

Словник нейромереж: {N['vocab_size']} лем, з них {N['w2v_vocab_hit']:.1%} мають готовий вектор Word2Vec.

## 5. Мовна модель як фільтр якості

{table(["модель", "нат/символ на БРУК (held-out)", "медіана на відгуках", "AUC виявлення російськомовних", "виявлено на порозі"],
       [[m, Q['heldout_bruk_nll'][m], Q['reviews_nll_median'][m], Q['auc_detect_ru'][m], f"{Q['filter'][m]['recall_vs_proxy']:.1%}"] for m in ['lstm', 'bigram']])}

Проксі-мітка «не українською» (літери ы/э/ъ/ё або часті російські слова): {Q['ru_proxy_count']} відгуків.
Серед позначених LSTM, але не проксі-міткою, трапляються і російські тексти без цих літер, і короткі українські відгуки — друге є хибними тривогами.

## 6. Аспекти та пошук

{table(["аспект", "частка в негативі", "частка в позитиві", "у скільки разів частіше в негативі"],
       [[r['аспект'], r['негатив'], r['позитив'], r['у скільки разів частіше в негативі']] for r in A['aspect_share']])}

Негативних відгуків, у яких знайдено хоча б один аспект: {A['negatives_with_any_aspect']:.1%}.

Частка позитивних (5 зірок) серед топ-5 результатів пошуку без фільтра:
{', '.join(f"«{q}» — {v:.0%}" for q, v in A['search_positive_share_top5'].items())}.
"""
open(REPORTS / "REPORT.md", "w", encoding="utf-8").write(md)
print(md)
