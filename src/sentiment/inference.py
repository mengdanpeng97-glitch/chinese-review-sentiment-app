from __future__ import annotations
from collections import OrderedDict
from pathlib import Path
import joblib
import numpy as np
import torch

from .data import ROOT
from .utils import read_json
from .text import normalize_review
from .lstm import load_inference_artifact, encode_texts, _predict_encoded as _predict_lstm
from .bilstm import load_bilstm_artifact, _predict_encoded as _predict_bilstm

MODEL_REGISTRY = OrderedDict([
    ("tfidf_svm", {"display_name": "TF-IDF + SVM", "kind": "svm", "summary": "字符级 TF-IDF 2–4 gram + LinearSVC，最终测试 Accuracy 94.00%"}),
    ("embedding_lstm", {"display_name": "Embedding + LSTM", "kind": "lstm", "summary": "jieba 词级 Embedding + 单向 LSTM，最终测试 Accuracy 93.17%"}),
    ("embedding_bilstm", {"display_name": "Embedding + BiLSTM", "kind": "bilstm", "summary": "jieba 词级 Embedding + 双向 LSTM，最终测试 Accuracy 92.65%"}),
    ("embedding_bilstm_attention", {"display_name": "Embedding + BiLSTM + Attention", "kind": "bilstm", "summary": "在 BiLSTM 上增加加性注意力池化，最终测试 Accuracy 92.58%"}),
])

class SentimentPredictor:
    def __init__(self, model_name: str, root: Path | str = ROOT):
        if model_name not in MODEL_REGISTRY: raise KeyError(f"unknown model: {model_name}")
        self.model_name = model_name; self.root = Path(root); self.meta = MODEL_REGISTRY[model_name]; self.display_name = self.meta["display_name"]; self.kind = self.meta["kind"]
        self.artifact_dir = self.root / "artifacts" / model_name; self.model = None; self.vocab = None; self.max_len = None
        if self.kind == "svm":
            self.model = joblib.load(self.artifact_dir / "model.joblib")
        elif self.kind == "lstm":
            self.model, self.vocab, self.max_len = load_inference_artifact(self.artifact_dir)
        else:
            self.model, self.vocab, self.max_len = load_bilstm_artifact(self.artifact_dir)

    def predict(self, texts: list[str]) -> list[dict]:
        if not isinstance(texts, (list, tuple)): raise TypeError("texts must be a list")
        cleaned = [normalize_review(t) for t in texts]
        if any(not x for x in cleaned): raise ValueError("评论不能为空")
        if self.kind == "svm":
            preds = self.model.predict(cleaned).astype(int); scores = self.model.decision_function(cleaned).astype(float)
            return [{"model": self.model_name, "display_name": self.display_name, "text": raw, "cleaned_text": clean, "prediction": int(y), "label": "正面" if int(y) == 1 else "负面", "positive_probability": None, "decision_score": float(s), "score_kind": "decision_score", "score": float(s)} for raw, clean, y, s in zip(texts, cleaned, preds, scores)]
        ids, lengths, _ = encode_texts(cleaned, self.vocab, self.max_len)
        if self.kind == "lstm": probs = _predict_lstm(self.model, ids, lengths)
        else: probs = _predict_bilstm(self.model, ids, lengths)
        preds = (probs >= 0.5).astype(int)
        return [{"model": self.model_name, "display_name": self.display_name, "text": raw, "cleaned_text": clean, "prediction": int(y), "label": "正面" if int(y) == 1 else "负面", "positive_probability": float(p), "decision_score": None, "score_kind": "positive_probability", "score": float(p)} for raw, clean, y, p in zip(texts, cleaned, preds, probs)]

_CACHE: dict[tuple[str, str], SentimentPredictor] = {}

def get_predictor(model_name: str, root: Path | str = ROOT) -> SentimentPredictor:
    key = (model_name, str(Path(root).resolve()))
    if key not in _CACHE: _CACHE[key] = SentimentPredictor(model_name, root)
    return _CACHE[key]

def predict_text(model_name: str, text: str, root: Path | str = ROOT) -> dict:
    return get_predictor(model_name, root).predict([text])[0]

def predict_texts_all_models(texts: list[str], root: Path | str = ROOT) -> list[dict]:
    results = []
    for name in MODEL_REGISTRY:
        for r in get_predictor(name, root).predict(texts): r["model"] = name; results.append(r)
    return results

def model_information(model_name: str, root: Path | str = ROOT) -> dict:
    d = Path(root) / "artifacts" / model_name; m = read_json(d / "metrics_test.json"); r = read_json(d / "resolved_config.json")
    return {"model": model_name, **MODEL_REGISTRY[model_name], "accuracy": m["accuracy"], "macro_f1": m["f1_macro"], "roc_auc": m.get("roc_auc"), "evaluation_split": m.get("split"), "model_sha256": r.get("model_sha256")}

def clear_model_cache() -> None:
    _CACHE.clear()
