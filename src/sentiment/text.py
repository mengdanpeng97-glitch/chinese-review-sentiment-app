from __future__ import annotations
from collections import Counter
from pathlib import Path
import json, re, unicodedata
import jieba

PAD_TOKEN = "<PAD>"; UNK_TOKEN = "<UNK>"; PAD_ID = 0; UNK_ID = 1
URL_RE = re.compile(r"(?:https?://|www\.)[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+", re.I)
EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", re.I)
PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
CONTACT_RE = re.compile(r"(?i)(?:qq|微信|薇信|vx|v信)\s*[:：]?\s*(?=[A-Za-z0-9_-]{5,})(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{5,}")

def normalize_review(text: str, redact_contacts: bool = True) -> str:
    """Apply the same surface normalization used before training.

    Training data was already cleaned before model fitting; this function makes
    interactive inference use the same NFKC, whitespace and contact-redaction
    rules as the dataset-building pipeline.
    """
    x = unicodedata.normalize("NFKC", str(text))
    x = x.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    x = re.sub(r"\s+", " ", x).strip()
    if redact_contacts:
        for pat in (URL_RE, EMAIL_RE, PHONE_RE, CONTACT_RE): x = pat.sub(" ", x)
        x = re.sub(r"\s+", " ", x).strip()
    return x

def normalize_token(token: str) -> str:
    token = token.strip()
    return token.lower() if token.isascii() else token

def tokenize(text: str) -> list[str]:
    return [normalize_token(t) for t in jieba.lcut(normalize_review(str(text))) if t and t.strip()]

class Vocabulary:
    def __init__(self, itos: list[str]):
        if itos[:2] != [PAD_TOKEN, UNK_TOKEN]: raise ValueError("vocabulary must start with PAD, UNK")
        if len(set(itos)) != len(itos): raise ValueError("duplicate tokens in vocabulary")
        self.itos = list(itos); self.stoi = {t: i for i, t in enumerate(itos)}
    def __len__(self): return len(self.itos)
    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        return [self.stoi.get(t, UNK_ID) for t in tokens[:max_len]]
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, ensure_ascii=False), encoding="utf-8")
    @classmethod
    def load(cls, path: Path) -> "Vocabulary":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["itos"])

def build_vocabulary(texts, min_freq: int = 2, max_size: int = 30000):
    counter = Counter()
    for text in texts: counter.update(tokenize(str(text)))
    eligible = [(tok, freq) for tok, freq in counter.items() if tok not in {PAD_TOKEN, UNK_TOKEN} and freq >= min_freq]
    eligible.sort(key=lambda x: (-x[1], x[0]))
    selected = eligible[: max(0, max_size - 2)]
    itos = [PAD_TOKEN, UNK_TOKEN] + [tok for tok, _ in selected]
    vocab = Vocabulary(itos)
    kept = sum(freq for _, freq in selected); total = sum(counter.values())
    stats = {"train_tokens": int(total), "unique_tokens": int(len(counter)), "eligible_min_freq": int(len(eligible)), "vocab_size": int(len(vocab)), "min_freq": int(min_freq), "max_size": int(max_size), "token_coverage_in_train": float(kept / total) if total else 0.0}
    return vocab, stats
