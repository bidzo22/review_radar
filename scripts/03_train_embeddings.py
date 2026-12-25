"""Крок 3. Word2Vec: передтренування на БРУК і дотренування на відгуках.

Чому Word2Vec, а не GloVe:
  1. Відгуків мало (~1800), тож вектори треба передтренувати на великому корпусі і ДОНАВЧИТИ
     на відгуках. gensim.Word2Vec уміє продовжувати навчання (build_vocab(update=True)).
     GloVe для цього довелося б перерахувати з нуля разом із матрицею співвживань.
  2. Готових якісних українських векторів GloVe немає; самим рахувати матрицю співвживань
     для БРУК — зайва пам'ять без очікуваного виграшу на такому малому корпусі.
Чому skip-gram, а не CBOW: у відгуках багато рідкісних слів (назви страв, імена офіціантів),
а skip-gram краще навчає вектори рідкісних слів.
Чому леми: у БРУК і відгуках одне слово має десятки форм; леми збирають статистику в один вектор.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_PROCESSED, MODELS, REPORTS, SEED, NEGATIVE
from src import text as T
W2V = dict(vector_size=100, window=5, sg=1, negative=10, workers=1, seed=SEED)
# Словник гіперпараметрів Word2Vec, спільний для всіх моделей:
# vector_size=100 — розмірність вектора слова,
# window=5 — розмір контекстного вікна,
# sg=1 — алгоритм Skip-gram (а не CBOW),
# negative=10 — кількість негативних прикладів,
# workers=1 — один потік (для відтворюваності),
# seed=SEED — фіксоване зерно випадковості.

report = {}
# Порожній словник для збору метрик цього кроку.


train = pd.read_csv(DATA_PROCESSED / "train.csv")
# Читаємо тренувальний набір відгуків.

val = pd.read_csv(DATA_PROCESSED / "val.csv")
# Читаємо валідаційний набір відгуків.

# Навчаємо вектори тільки на train-відгуках: val і test мають імітувати майбутні, ще не бачені тексти
# Коментар-пояснення: чому вектори вчимо лише на train.

review_sents = [T.lemmas(r) for r in train["review"]]
# Перетворюємо кожен тренувальний відгук у список лем (речення для Word2Vec).

val_sents = [T.lemmas(r) for r in val["review"]]
# Те саме для валідаційних відгуків (потрібно лише для вимірювання покриття).

report["review_tokens_train"] = sum(map(len, review_sents))
# Рахуємо загальну кількість токенів (лем) у тренувальних відгуках і записуємо в звіт.


bruk = pickle.load(open(DATA_PROCESSED / "bruk_sentences.pkl", "rb"))["lemmas"]
# Завантажуємо з pickle раніше підготовлені речення корпусу БРУК (у вигляді списків лем).


# ---------------- A. Тільки БРУК (загальна мова)
# Роздільник: модель, навчена виключно на загальному корпусі.

bruk_path = MODELS / "w2v_bruk.model"
# Шлях, куди буде збережена (або звідки завантажена) модель на БРУК.

if bruk_path.exists():
    # Якщо модель уже існує на диску...
    m_bruk = Word2Vec.load(str(bruk_path))
    # ...просто завантажуємо її.
else:
    # Інакше навчаємо з нуля.
    m_bruk = Word2Vec(bruk, min_count=5, epochs=15, **W2V)
    # Навчаємо Word2Vec на реченнях БРУК:
    # min_count=5 — ігноруємо слова, що зустрілися менше 5 разів,
    # epochs=15 — 15 епох навчання,
    # **W2V — підставляємо спільні гіперпараметри.
    m_bruk.save(str(bruk_path))
    # Зберігаємо навчену модель на диск.


# ---------------- B. Тільки відгуки (мова домену, але мало даних)
# Роздільник: модель, навчена лише на відгуках.

m_rev = Word2Vec(review_sents, min_count=3, epochs=30, **W2V)
# Навчаємо Word2Vec тільки на тренувальних відгуках:
# min_count=3 — через малий обсяг даних знижуємо поріг частоти,
# epochs=30 — більше епох, бо даних мало.


# ---------------- C. Transfer learning: БРУК -> дотренування на відгуках
# Роздільник: підхід з перенесенням знань (спочатку загальна мова, потім домен).

m_tl = Word2Vec.load(str(bruk_path))
# Завантажуємо вже навчену на БРУК модель як стартову точку.

m_tl.min_count = 3                                           # нові слова з відгуків достатньо 3 разів
# Знижуємо поріг частоти, щоб нові доменні слова (які рідко зустрічалися в БРУК) потрапили у словник.

m_tl.build_vocab(review_sents, update=True)                  # додаємо слова домену: «офіціантка», «бао»...
# Оновлюємо словник моделі, додаючи нові слова з відгуків (update=True).

m_tl.train(review_sents, total_examples=len(review_sents), epochs=15)
# Дотренуємо модель на відгуках протягом 15 епох.

m_tl.save(str(MODELS / "w2v_reviews_tl.model"))
# Зберігаємо дотреновану модель на диск.


models = {"БРУК": m_bruk.wv, "відгуки": m_rev.wv, "БРУК → відгуки": m_tl.wv}
# Словник трьох наборів векторів (KeyédVectors) для зручного порівняння.


# ---------------- Покриття: скільки слів нових (val) відгуків модель знає
# Роздільник: вимірювання, яку частку слів з валідації «знає» кожна модель.

def coverage(kv, sents):
    # Функція, яка рахує частку токенів з sents, наявних у словнику kv.
    toks = [w for s in sents for w in s]
    # Збираємо всі токени з усіх речень в один плоский список.
    return round(sum(w in kv for w in toks) / len(toks), 4)
    # Рахуємо частку відомих токенів і округлюємо до 4 знаків.


report["vocab"] = {n: len(kv) for n, kv in models.items()}
# Записуємо в звіт розмір словника кожної з трьох моделей.

report["val_coverage"] = {n: coverage(kv, val_sents) for n, kv in models.items()}
# Записуємо в звіт покриття валідаційних відгуків кожною моделлю.

# ---------------- Якісна перевірка на словах домену
# Роздільник: якісна (ручна) перевірка — які слова модель вважає найближчими до доменних.

probe = ["офіціант", "смачний", "чекати", "холодний", "ціна", "атмосфера", "брудний"]
# Список контрольних слів з домену ресторанних відгуків для перевірки якості векторів.

report["neighbors"] = {n: {w: [x for x, _ in kv.most_similar(w, topn=6)] if w in kv else None for w in probe}
                       for n, kv in models.items()}
# Для кожної моделі і для кожного слова з probe:
# - якщо слово є у словнику — беремо 6 найближчих сусідів,
# - якщо слова немає — записуємо None.
# Результат зберігаємо у звіт.


# ---------------- Кількісна перевірка на цільовій задачі: середній вектор + LogReg, F1 негативу на val
# Роздільник: кількісна перевірка — наскільки добре вектори працюють у реальній задачі класифікації.

def doc_vectors(kv, sents):
    # Функція, яка перетворює список речень у матрицю векторів документів.
    return np.stack([np.mean([kv[w] for w in s if w in kv], axis=0) if any(w in kv for w in s)
                     else np.zeros(kv.vector_size) for s in sents])
    # Для кожного речення:
    # - якщо є хоча б одне відоме слово — беремо середнє арифметичне його векторів,
    # - якщо жодного відомого слова немає — ставимо нульовий вектор.


report["downstream_f1_neg_val"] = {}
# Готуємо місце в звіті для F1-оцінок негативного класу.

for n, kv in models.items():
    # Проходимо по всіх трьох наборах векторів.

    sc = StandardScaler().fit(doc_vectors(kv, review_sents))
    # Навчаємо StandardScaler на векторах тренувальних документів (нормалізація ознак).

    clf = LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced")
    # Створюємо логістичну регресію:
    # max_iter=2000 — достатня кількість ітерацій,
    # C=0.5 — помірна регуляризація,
    # class_weight="balanced" — компенсуємо дисбаланс класів.

    clf.fit(sc.transform(doc_vectors(kv, review_sents)), train["label"])
    # Навчаємо класифікатор на масштабованих векторах тренувальних відгуків.

    pred = clf.predict(sc.transform(doc_vectors(kv, val_sents)))
    # Отримуємо передбачення на валідаційних відгуках.

    report["downstream_f1_neg_val"][n] = round(f1_score(val["label"], pred, pos_label=NEGATIVE), 4)
    # Рахуємо F1 саме для негативного класу і записуємо в звіт (округлено до 4 знаків).


json.dump(report, open(REPORTS / "03_embeddings.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# Зберігаємо весь звіт у JSON-файл.

for k, v in report.items():
    # Проходимо по всіх пунктах звіту.
    print(f"{k}: {v}")
    # Друкуємо кожен ключ і значення.