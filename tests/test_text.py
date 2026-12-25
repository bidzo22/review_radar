"""Тести обробки тексту. Запуск: pytest -q

Чому тести саме тут: помилка в обробці тексту не падає з винятком — модель просто тихо
починає гірше працювати. Тести ловлять такі зміни до того, як їх побачить замовник.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import text as T
from src.quality import clean_for_lm


def test_latin_lookalikes_fixed_inside_cyrillic_words():
    # Приклад із реальних даних: «цiлий зал» набрано з латинською i
    assert T.normalize("цiлий зал") == "цілий зал"


def test_english_words_untouched():
    assert T.normalize("wifi працює") == "wifi працює"


def test_literal_newline_removed():
    assert "\\n" not in T.normalize("смачно.\\nДякую")


def test_apostrophe_kept_in_token():
    assert T.tokenize("Сім’я задоволена") == ["сім'я", "задоволена"]


def test_negation_is_not_a_stopword():
    assert "не_смачний" in T.preprocess("Було не смачно", "lemma", join_negation=True) or \
           "не_смачно" in T.preprocess("Було не смачно", "lemma", join_negation=True)


def test_negation_kept_without_join():
    assert "не" in T.preprocess("не смачно", "lemma", join_negation=False)


def test_lemmatization_merges_forms():
    assert T.lemma("офіціанта") == T.lemma("офіціантом") == "офіціант"


def test_clean_for_lm_keeps_only_letters():
    assert clean_for_lm("Супер!!! 10/10 :)") == "супер"
