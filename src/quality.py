"""Символьна мовна модель: наскільки текст «схожий на українську мову».

Навіщо в продукті: перед класифікацією відфільтрувати відгуки іншою мовою, транслітом
або спам-набори символів. Модель тональності навчалась на українських відгуках і на таких
текстах помиляється мовчки. Мовна модель дає число, за яким це видно.
"""
import math
import re
from collections import Counter

import torch
import torch.nn as nn

from src import text as T

ALPHABET = list(" абвгґдеєжзиіїйклмнопрстуфхцчшщьюя'-.,!?0123456789")
BOS, UNK = 0, 1
ITOS = ["<s>", "<unk>"] + ALPHABET
STOI = {c: i for i, c in enumerate(ITOS)}


def clean_for_lm(text: str) -> str:
    """Та сама очистка і для корпусу, і для відгуків: лише літери, апостроф, дефіс і пробіли."""
    text = re.sub(r"[^\w'\- ]|[\d_]", " ", T.normalize(text))
    return re.sub(r"\s+", " ", text).strip()


def encode(text: str):
    # Усе поза українським алфавітом (зокрема ы, э, латиниця) -> <unk>. Для мовної моделі це сигнал.
    return [BOS] + [STOI.get(c, UNK) for c in text]


class CharLM(nn.Module):
    def __init__(self, emb=32, hidden=192):
        super().__init__()
        self.emb = nn.Embedding(len(ITOS), emb)
        self.rnn = nn.LSTM(emb, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(ITOS))

    def forward(self, x):
        out, _ = self.rnn(self.emb(x))
        return self.head(out)


@torch.no_grad()
def nll_per_char(model, text: str, max_chars=400) -> float:
    """Середня «здивованість» моделі на символ (нати). Більше -> менш схоже на українську."""
    ids = torch.tensor([encode(text[:max_chars])])
    if ids.size(1) < 3:
        return float("nan")
    model.eval()
    logits = model(ids[:, :-1])
    return nn.functional.cross_entropy(logits[0], ids[0, 1:]).item()


class CharBigram:
    """Базова лінія: частоти пар символів зі згладжуванням Лапласа."""

    def __init__(self, texts):
        self.pair, self.single = Counter(), Counter()
        for t in texts:
            ids = encode(t)
            self.pair.update(zip(ids, ids[1:])); self.single.update(ids[:-1])

    def nll_per_char(self, text, max_chars=400):
        ids = encode(text[:max_chars])
        V = len(ITOS)
        return sum(-math.log((self.pair[(a, b)] + 1) / (self.single[a] + V)) for a, b in zip(ids, ids[1:])) / max(1, len(ids) - 1)
