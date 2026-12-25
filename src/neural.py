"""Нейромережеві класифікатори відгуків: RNN, LSTM, Transformer.

Навіщо нейромережа поверх TF-IDF: мішок слів не бачить порядку слів
(«не дуже смачно, але обслуговування чудове»). Послідовні моделі читають текст по порядку.
"""
from collections import Counter

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

PAD, UNK = 0, 1
MAX_LEN = 200            # 90% відгуків коротші; довші обрізаємо, щоб батчі не роздувались


class Vocab:
    def __init__(self, token_lists, min_count=2):
        counts = Counter(t for toks in token_lists for t in toks)
        self.itos = ["<pad>", "<unk>"] + sorted(w for w, c in counts.items() if c >= min_count)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens):
        return [self.stoi.get(t, UNK) for t in tokens[:MAX_LEN]] or [UNK]

    def __len__(self):
        return len(self.itos)


def batches(encoded, labels, batch_size, shuffle, generator=None):
    order = torch.randperm(len(encoded), generator=generator) if shuffle else torch.arange(len(encoded))
    for k in range(0, len(order), batch_size):
        idx = order[k:k + batch_size].tolist()
        seqs = [encoded[i] for i in idx]
        lengths = torch.tensor([len(s) for s in seqs])
        X = torch.full((len(seqs), int(lengths.max())), PAD)
        for r, s in enumerate(seqs):
            X[r, :len(s)] = torch.tensor(s)
        yield X, lengths, torch.tensor([labels[i] for i in idx])


def embedding_matrix(vocab, kv, dim):
    """Transfer learning: беремо вектори Word2Vec для відомих слів, решту ініціалізуємо випадково."""
    weights = torch.randn(len(vocab), dim) * 0.1
    weights[PAD] = 0
    hits = 0
    for i, w in enumerate(vocab.itos):
        if w in kv:
            weights[i] = torch.tensor(kv[w]); hits += 1
    return weights, hits / len(vocab)


class RecurrentClassifier(nn.Module):
    """RNN або LSTM: читає леми по порядку, класифікує за останнім прихованим станом."""

    def __init__(self, vocab_size, cell="lstm", emb_dim=100, hidden=64, pretrained=None, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if pretrained is not None:
            self.emb.weight.data.copy_(pretrained)
        rnn = {"rnn": nn.RNN, "lstm": nn.LSTM}[cell]
        self.rnn = rnn(emb_dim, hidden, batch_first=True)
        self.cell = cell
        self.drop = nn.Dropout(dropout)          # даних мало -> dropout проти перенавчання
        self.head = nn.Linear(hidden, 2)         # логіти; softmax уже всередині CrossEntropyLoss
        if cell == "lstm":                       # forget gate bias = 1: мережа на старті «пам'ятає»
            for name, p in self.rnn.named_parameters():
                if "bias" in name:
                    p.data.zero_(); p.data[hidden:2 * hidden] = 1.0

    def forward(self, x, lengths):
        # pack_padded_sequence: RNN не читає паддінги, останній стан = стан на останньому справжньому слові
        packed = pack_padded_sequence(self.drop(self.emb(x)), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if self.cell == "lstm" else h   # LSTM повертає (h, c)
        return self.head(self.drop(h[-1]))


class TransformerClassifier(nn.Module):
    """Трансформер-енкодер: усі слова «дивляться» одне на одного через увагу, потім середнє по тексту."""

    def __init__(self, vocab_size, emb_dim=100, heads=4, layers=2, ff=128, pretrained=None, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if pretrained is not None:
            self.emb.weight.data.copy_(pretrained)
        self.pos = nn.Embedding(MAX_LEN, emb_dim)   # увага не знає порядку — додаємо позиції
        layer = nn.TransformerEncoderLayer(emb_dim, heads, ff, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(emb_dim, 2)

    def forward(self, x, lengths):
        mask = x == PAD
        h = self.emb(x) + self.pos(torch.arange(x.size(1)))
        h = self.encoder(h, src_key_padding_mask=mask)   # без каузальної маски: класифікатор бачить увесь текст
        h = h.masked_fill(mask.unsqueeze(-1), 0).sum(1) / lengths.unsqueeze(1)
        return self.head(h)


@torch.no_grad()
def predict_proba(model, encoded, batch_size=128):
    model.eval()
    out = []
    for X, L, _ in batches(encoded, [0] * len(encoded), batch_size, shuffle=False):
        out.append(torch.softmax(model(X, L), dim=1))
    return torch.cat(out).numpy()
