"""Аспекти скарг і пошук схожих відгуків на основі Word2Vec.

Навіщо: менеджеру мало знати, що відгук негативний. Потрібно знати, НА ЩО скаржаться
(очікування, персонал, чистота) і швидко знайти всі схожі випадки.
"""
from collections import Counter

import numpy as np

from src import text as T

# Початкові слова для аспектів задає людина, яка знає бізнес. Модель лише розширює списки.
ASPECT_SEEDS = {
    "очікування": ["чекати", "довго", "година", "хвилина", "прочекати"],
    "персонал": ["офіціант", "офіціантка", "персонал", "адміністратор", "обслуговування"],
    "смак": ["смачний", "несмачний", "смак", "страва", "їжа"],
    "температура і свіжість": ["холодний", "гарячий", "свіжий", "сирий", "теплий"],
    "ціна": ["ціна", "дорогий", "дешевий", "рахунок", "вартість"],
    "чистота": ["брудний", "чистий", "туалет", "посуд", "брудно"],
    "атмосфера": ["атмосфера", "інтер'єр", "музика", "затишний", "затишно"],
}


# Слова, відібрані людиною зі списку кандидатів Word2Vec (reports/07_aspects_search.json -> candidates).
# Чому не беремо кандидатів автоматично: відгуків мало (~56 тис. слів), і сусіди у Word2Vec
# відбивають «настрій відгуку», а не тему. Наприклад, до «атмосфера» найближчі «чуйний», «комунікабельний»
# (з відгуків про персонал), до «ціна» — «холодня». Автоматичний словник давав би хибні аспекти.
APPROVED_EXPANSIONS = {
    "очікування": ["просидіти", "затримка", "повільно"],
    "персонал": ["комунікабельний", "професійність", "чуйний", "турботливий", "вихований", "привітливий",
                 "менеджер", "сервіс", "неввічливий"],
    "смак": ["смачнющий", "ситний", "жирний", "солоний", "посередній", "паніровка", "кислий", "смачно", "несмачно"],
    "температура і свіжість": ["сире", "холодне", "прокип'ятити"],
    "ціна": ["дорого", "недорого", "неякісний", "порція"],
    "чистота": ["вбиральня", "липкий", "брудно", "протерти"],
    "атмосфера": ["гостинний", "затишне", "стильний", "вишукано", "декор", "інтер'єр"],
}


def is_proper_name(word: str) -> bool:
    """Імена офіціантів («каріна», «артем») Word2Vec ставить поруч зі словом «офіціант».
    Для аспекту це шум, тому відкидаємо слова з тегами імені/прізвища з морфологічного словника."""
    return any({"Name", "Surn", "Patr"} & p.tag.grammemes for p in T._morph().parse(word)[:2])


def candidate_expansions(kv, topn=20, min_votes=2):
    """Кандидати для людини: слово має бути серед найближчих сусідів щонайменше двох початкових слів."""
    out = {}
    for aspect, seeds in ASPECT_SEEDS.items():
        votes = Counter()
        for s in (s for s in seeds if s in kv):
            for w, _ in kv.most_similar(s, topn=topn):
                if w not in seeds and len(w) > 3 and w not in T.stopwords() and not is_proper_name(w):
                    votes[w] += 1
        out[aspect] = [w for w, v in votes.most_common() if v >= min_votes]
    return out


def build_lexicon(kv=None):
    """Робочий словник = початкові слова + затверджені людиною розширення."""
    return {a: sorted(set(ASPECT_SEEDS[a]) | set(APPROVED_EXPANSIONS.get(a, []))) for a in ASPECT_SEEDS}


def tag_aspects(lemmas, lexicon):
    present = set(lemmas)
    return {a: sorted(present & set(words)) for a, words in lexicon.items() if present & set(words)}


class SemanticSearch:
    """Документ = середнє нормованих векторів його значущих лем. Схожість = косинус."""

    def __init__(self, kv, texts, lemma_lists):
        self.kv, self.texts = kv, list(texts)
        self.matrix = np.stack([self._vector(l) for l in lemma_lists])

    def _vector(self, lemmas):
        stop = T.stopwords()
        vecs = [self.kv.get_vector(w, norm=True) for w in lemmas if w in self.kv and w not in stop]
        v = np.mean(vecs, axis=0) if vecs else np.zeros(self.kv.vector_size)
        return v / (np.linalg.norm(v) + 1e-9)

    def query(self, text, k=5, mask=None):
        """mask — булевий масив документів, серед яких шукати (наприклад, лише негативні відгуки)."""
        sims = self.matrix @ self._vector(T.lemmas(text))
        if mask is not None:
            sims = np.where(mask, sims, -np.inf)
        top = np.argsort(-sims)[:k]
        return [(float(sims[i]), int(i), self.texts[i]) for i in top]
