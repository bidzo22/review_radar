"""Крок 2. Очищення відгуків, розбиття на train/val/test, підготовка корпусу БРУК і стоп-слів."""
import json
import pickle
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_RAW, DATA_PROCESSED, REPORTS, SEED, MIN_REVIEW_CHARS, NEGATIVE, POSITIVE
from src import text as T

report = {}
# Створюємо порожній словник, у який будемо збирати всі метрики та статистику обробки.

# ================================================================ 1. Відгуки
# Візуальний роздільник у коді: початок блоку обробки відгуків.

df = pd.read_csv(DATA_RAW / "reviews.csv")
# Читаємо CSV-файл з сирими відгуками у DataFrame pandas.

report["raw_rows"] = len(df)
# Записуємо в звіт початкову кількість рядків (відгуків) до будь-якої очистки.

df["review"] = df["review"].astype(str).str.strip()
# Перетворюємо стовпець review у рядки (на випадок NaN) і прибираємо пробіли на початку/в кінці.

# Порожні й дуже короткі відгуки («ок», «+») не несуть інформації для навчання
# Коментар-пояснення: чому видаляємо короткі відгуки.

df = df[df["review"].str.len() >= MIN_REVIEW_CHARS]
# Залишаємо тільки ті відгуки, довжина яких не менша за мінімально допустиму (MIN_REVIEW_CHARS).

# Дублікати: той самий текст, скопійований кілька разів, потрапив би і в train, і в test.
# Тоді модель «вгадувала» б відповідь, яку вже бачила, і метрики були б завищені.
# Коментар-пояснення: чому важливо прибирати дублікати.

df["norm"] = df["review"].map(T.normalize).str.replace(r"\s+", " ", regex=True)
# Створюємо нормалізовану версію тексту:
# 1) застосовуємо функцію T.normalize (ймовірно нижній регістр, прибирання зайвого),
# 2) замінюємо всі послідовності пробілів на один пробіл.

report["duplicates_removed"] = int(df.duplicated("norm").sum())
# Рахуємо, скільки рядків є дублікатами за нормалізованим текстом, і записуємо в звіт.

df = df.drop_duplicates("norm")
# Видаляємо дублікати, залишаючи тільки перше входження кожного унікального нормалізованого тексту.

# Мітка: 1–2 зірки -> негатив, 5 -> позитив
# Коментар-пояснення: як формуємо бінарну мітку з рейтингу.

df["label"] = df["rating"].map({1: NEGATIVE, 2: NEGATIVE, 5: POSITIVE})
# Перетворюємо рейтинг у бінарну мітку:
# 1 і 2 зірки → NEGATIVE, 5 зірок → POSITIVE.
# (рейтинги 3–4, ймовірно, відкидаються, бо map повертає NaN).

report["rating_counts"] = df["rating"].value_counts().sort_index().to_dict()
# Рахуємо, скільки відгуків кожного рейтингу, сортуємо за значенням рейтингу і зберігаємо у звіт.

report["label_counts"] = df["label"].value_counts().sort_index().to_dict()
# Рахуємо, скільки позитивних і негативних міток, сортуємо і зберігаємо у звіт.

report["n_restaurants"] = int(df["restaurant_id"].nunique())
# Рахуємо кількість унікальних ресторанів і записуємо в звіт.

report["chars_median"] = int(df["review"].str.len().median())
# Обчислюємо медіанну довжину відгуку в символах і записуємо в звіт.

report["chars_p90"] = int(df["review"].str.len().quantile(0.9))
# Обчислюємо 90-й перцентиль довжини відгуку і записуємо в звіт.

# Якість тексту: змішані алфавіти та російські літери
# Коментар-пояснення: далі аналізуємо якість української мови в текстах.

df["mixed_words"] = df["review"].map(T.count_mixed_words)
# Для кожного відгуку рахуємо кількість слів зі змішаними алфавітами (наприклад, українська + російська/латиниця).

report["share_with_mixed_words"] = round(float((df["mixed_words"] > 0).mean()), 4)
# Частка відгуків, у яких є хоча б одне слово зі змішаними алфавітами (округлено до 4 знаків).

report["share_with_ru_letters"] = round(float(df["review"].str.contains("[ыэъё]", case=False).mean()), 4)
# Частка відгуків, у яких зустрічаються специфічно російські літери (ы, э, ъ, ё).

report["example_mixed"] = df.loc[df["mixed_words"] > 0, "review"].head(3).str[:120].tolist()
# Беремо перші 3 приклади відгуків зі змішаними словами (обрізані до 120 символів) і зберігаємо у звіт.

# Розбиття 70/15/15 зі стратифікацією: частка негативу однакова в усіх частинах.
# val потрібен для вибору порогу та ранньої зупинки; test відкриваємо один раз, у самому кінці.
# Коментар-пояснення: стратегія розбиття даних.

train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
# Ділимо дані на train (70 %) і rest (30 %) зі стратифікацією за міткою (щоб частка класів збереглася).

val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=SEED)
# Ділимо rest навпіл: 15 % validation і 15 % test (також зі стратифікацією).

cols = ["restaurant_id", "rating", "label", "review"]
# Список стовпців, які будемо зберігати у фінальних файлах.

for name, part in [("train", train), ("val", val), ("test", test)]:
    # Цикл по трьох частинах даних: train, val, test.
    part[cols].to_csv(DATA_PROCESSED / f"{name}.csv", index=False)
    # Зберігаємо вибрані стовпці у CSV-файл (без індексу).
    report[f"{name}_size"] = len(part)
    # Записуємо розмір цієї частини у звіт.
    report[f"{name}_neg_share"] = round(float((part["label"] == NEGATIVE).mean()), 3)
    # Записуємо частку негативних відгуків у цій частині (округлено до 3 знаків).

# ================================================================ 2. Корпус БРУК
# Візуальний роздільник: початок блоку обробки корпусу БРУК.

sents_tokens, sents_lemmas, pairs = [], [], []
# Створюємо три порожні списки:
# sents_tokens  — речення як списки токенів (словоформ),
# sents_lemmas  — речення як списки лем,
# pairs         — усі пари (словоформа, лема, теги) для подальшої статистики.

for path in sorted((DATA_RAW / "bruk" / "disambig").glob("*.xml")):
    # Перебираємо всі XML-файли в папці disambig, відсортовані за іменем.

    for sent in ET.parse(path).getroot().iter("sentence"):
        # Парсимо XML і ітеруємося по всіх елементах <sentence>.

        toks, lems = [], []
        # Тимчасові списки токенів і лем для поточного речення.

        for tok in sent.iter("token"):
            # Ітеруємося по всіх токенах всередині речення.

            value, lem, tags = tok.get("value") or "", (tok.get("lemma") or "").lower(), tok.get("tags") or ""
            # Зчитуємо атрибути токена:
            # value — словоформа,
            # lemma — лема (у нижньому регістрі),
            # tags  — морфологічні теги.
            # Якщо атрибута немає — підставляємо порожній рядок.

            if tags.startswith("punct") or not re.search(r"[А-Яа-яІіЇїЄєҐґ]", value):
                # Пропускаємо пунктуацію та токени без українських літер.
                continue

            toks.append(T.normalize(value)); lems.append(lem)
            # Додаємо нормалізовану словоформу і лему до списків поточного речення.

            pairs.append((T.normalize(value), lem, tags))
            # Зберігаємо трійку (словоформа, лема, теги) для подальшого аналізу.

        if len(toks) >= 3:
            # Залишаємо тільки речення, у яких є щонайменше 3 змістовні слова.
            sents_tokens.append(toks); sents_lemmas.append(lems)
            # Додаємо речення до загальних списків.

pickle.dump({"tokens": sents_tokens, "lemmas": sents_lemmas}, open(DATA_PROCESSED / "bruk_sentences.pkl", "wb"))
# Зберігаємо словник з реченнями (токени + леми) у бінарний файл pickle.

report["bruk_sentences"] = len(sents_tokens)
# Записуємо в звіт кількість збережених речень.

report["bruk_words"] = sum(map(len, sents_tokens))
# Записуємо в звіт загальну кількість слів у всіх реченнях.


# Стоп-слова з корпусу: найчастіші службові частини мови. Заперечення прибирає src/text.py
# Коментар-пояснення: як формуємо список стоп-слів.

func = Counter(l for _, l, tags in pairs if tags.split(":")[0] in {"conj", "prep", "part", "intj"} or ":pron" in tags)
# Рахуємо частоти лем, які є службовими частинами мови:
# conj (сполучник), prep (прийменник), part (частка), intj (вигук) або займенник (pron).

stop = sorted({w for w, _ in func.most_common(150)} | {"бути"})
# Беремо 150 найчастіших службових лем, додаємо "бути" і сортуємо отриману множину.

json.dump(stop, open(DATA_PROCESSED / "uk_stopwords.json", "w", encoding="utf-8"), ensure_ascii=False)
# Зберігаємо список стоп-слів у JSON-файл (з підтримкою українських літер).

report["stopwords_n"] = len(stop)
# Записуємо в звіт кількість стоп-слів.


# Перевірка лематизатора на еталонній розмітці: чи можна йому довіряти?
# Коментар-пояснення: оцінюємо якість лематизатора на золотому стандарті БРУК.

random.seed(SEED)
# Фіксуємо генератор випадкових чисел для відтворюваності.

sample = random.sample(pairs, 20000)
# Випадково вибираємо 20 000 пар (словоформа, лема, теги) з корпусу.

report["lemmatizer_accuracy_bruk"] = round(sum(T.lemma(v) == g for v, g, _ in sample) / len(sample), 4)
# Обчислюємо accuracy лематизатора T.lemma на цій вибірці і округлюємо до 4 знаків.


# Чи знає словник pymorphy3 слова з відгуків? Незнайомі слова він лематизує «навмання»
# Коментар-пояснення: перевіряємо покриття словника на текстах відгуків.

review_tokens = [t for r in train["review"] for t in T.tokenize(r) if re.match("[а-яіїєґ]", t)]
# Збираємо всі токени з тренувальних відгуків, які починаються з української літери.

morph = T._morph()
# Отримуємо об'єкт морфологічного аналізатора (pymorphy3).

known = sum(morph.word_is_known(t) for t in review_tokens)
# Рахуємо, скільки токенів словник "знає".

report["review_tokens_known_to_dictionary"] = round(known / len(review_tokens), 4)
# Частка відомих словнику токенів (округлено до 4 знаків).

unknown = Counter(t for t in review_tokens if not morph.word_is_known(t))
# Рахуємо частоти невідомих словнику слів.

report["top_unknown_review_words"] = unknown.most_common(15)
# Зберігаємо 15 найчастіших невідомих слів у звіт.


json.dump(report, open(REPORTS / "01_data_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
# Зберігаємо весь зібраний звіт у JSON-файл з відступами.

for k, v in report.items():
    # Проходимо по всіх ключах і значеннях звіту.
    print(f"{k}: {v}")
    # Друкуємо кожен пункт звіту у зручному вигляді.
