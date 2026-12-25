"""ReviewRadar — дашборд для менеджера мережі ресторанів.

Запуск:  streamlit run app.py
Перед запуском мають бути виконані скрипти 01–07 (вони створюють models/ і reports/).
"""
import json

import pandas as pd
import streamlit as st

from config import REPORTS
from src.service import get_radar

st.set_page_config(page_title="ReviewRadar", layout="wide")


@st.cache_resource            # моделі завантажуються один раз на весь час роботи застосунку
def radar():
    return get_radar()


@st.cache_data
def report(name):
    return json.load(open(REPORTS / name, encoding="utf-8"))


st.title("ReviewRadar")
st.caption("Моніторинг відгуків про заклади: тональність, причини скарг, пошук схожих випадків")

tab_new, tab_places, tab_search, tab_model = st.tabs(["Новий відгук", "Заклади", "Пошук скарг", "Якість моделей"])

# ------------------------------------------------------------------ 1. Аналіз одного відгуку
with tab_new:
    text = st.text_area("Текст відгуку", "Чекали замовлення півтори години, офіціант жодного разу не підійшов. "
                                         "Суп принесли холодний.", height=120)
    if st.button("Аналізувати", type="primary", key="analyze") and text.strip():
        a = radar().analyze(text)
        c1, c2, c3 = st.columns(3)
        c1.metric("Ймовірність негативу", f"{a.p_negative:.0%}")
        c2.metric("Рішення моделі", "негатив" if a.is_negative else "позитив")
        c3.metric("Схожість на українську", "низька" if a.suspicious_language else "нормальна",
                  help=f"Мовна модель: {a.language_score:.2f} нат/символ, поріг {radar().lm_threshold:.2f}")
        if a.suspicious_language:
            st.warning(a.action)
        elif a.is_negative:
            st.error(a.action)
        else:
            st.success(a.action)
        if a.aspects:
            st.write("**Про що відгук:** " + "; ".join(f"{k} ({', '.join(v)})" for k, v in a.aspects.items()))
        if a.is_negative:
            st.write("**Схожі скарги раніше:**")
            st.dataframe(pd.DataFrame(radar().similar(text, k=5, only_negative=True)), width="stretch")

# ------------------------------------------------------------------ 2. Огляд закладів
with tab_places:
    r7 = report("07_aspects_search.json")
    st.subheader("Частка негативу і головна причина скарг")
    st.dataframe(pd.DataFrame(r7["restaurants"]), width="stretch", hide_index=True)
    st.subheader("Про що пишуть у негативних відгуках частіше, ніж у позитивних")
    share = pd.DataFrame(r7["aspect_share"]).set_index("аспект")
    st.bar_chart(share["у скільки разів частіше в негативі"])
    st.caption("Аспекти визначаються за словником, який затвердила людина (src/aspects.py). "
               "Статистика — за оцінками користувачів, не за прогнозом моделі.")

# ------------------------------------------------------------------ 3. Пошук
with tab_search:
    query = st.text_input("Опишіть проблему своїми словами", "брудний посуд і туалет")
    only_neg = st.checkbox("Шукати лише серед негативних відгуків", value=True,
                           help="Без фільтра схожими виявляються й похвали з тими самими словами («не дорого»)")
    k = st.slider("Скільки результатів", 3, 20, 5)
    if st.button("Шукати", key="search"):
        st.dataframe(pd.DataFrame(radar().similar(query, k=k, only_negative=only_neg)), width="stretch")

# ------------------------------------------------------------------ 4. Прозорість: як модель перевіряли
with tab_model:
    b, n = report("04_baseline.json"), report("05_neural.json")
    neg = b["test_report"]["негатив"]
    st.write(f"У роботі: **TF-IDF + логістична регресія** ({b['chosen_variant']}), поріг {b['threshold']:.2f}.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Знаходить скарг (recall)", f"{neg['recall']:.0%}")
    c2.metric("Точність тривог (precision)", f"{neg['precision']:.0%}")
    c3.metric("F1 негативу", f"{neg['f1-score']:.3f}")
    # Чесне порівняння: усі моделі при однаковому порозі 0,5
    rows = [{"модель": "TF-IDF + LogReg (у роботі)", "F1 негативу, test": b["test_f1_neg_default_0.5"]}]
    rows += [{"модель": k, "F1 негативу, test": v["test_mean"]} for k, v in n["summary"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Усі моделі при порозі 0,5; нейромережі — середнє за 3 сідами. Метрики вгорі — при робочому порозі. Детально: DECISIONS.md і reports/REPORT.md")
