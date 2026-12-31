from __future__ import annotations
import hashlib, json, logging, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import ROOT, load_dataset
from .metrics import binary_metrics
from .text import PAD_ID, UNK_ID, PAD_TOKEN, UNK_TOKEN, Vocabulary, build_vocabulary, tokenize
from .utils import collect_environment, read_json, set_seed, write_json

SMOKE_TEXTS = [
    "这个商品质量很好，物流也很快，非常满意。",
    "质量太差了，用了一天就坏了，非常失望。",
]

class EncodedReviewDataset(Dataset):
    def __init__(self, ids, lengths, labels):
        self.ids = ids; self.lengths = lengths; self.labels = labels
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.ids[idx], int(self.lengths[idx]), float(self.labels[idx])

def collate_batch(batch):
    max_len = max(item[0].numel() for item in batch)
    ids = torch.full((len(batch), max_len), PAD_ID, dtype=torch.long)
    lengths = torch.zeros(len(batch), dtype=torch.long); labels = torch.zeros(len(batch), dtype=torch.float32)
    for row, (seq, length, label) in enumerate(batch):
        ids[row, :length] = seq; lengths[row] = length; labels[row] = label
    return ids, lengths, labels

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, num_layers: int = 1, dropout: float = 0.3, padding_idx: int = PAD_ID):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=False, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout); self.classifier = nn.Linear(hidden_dim, 1)
    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden[-1])).squeeze(1)

def encode_texts(texts, vocab: Vocabulary, max_len: int):
    ids, lengths, raw_token_lengths = [], [], []
    for text in texts:
        tokens = tokenize(str(text)); raw_token_lengths.append(len(tokens)); enc = vocab.encode(tokens, max_len)
        if not enc: enc = [UNK_ID]
        ids.append(torch.tensor(enc, dtype=torch.long)); lengths.append(len(enc))
    return ids, lengths, raw_token_lengths

def _length_summary(raw_lengths):
    a = np.asarray(raw_lengths, dtype=int)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": int(a.max())}

def _run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train(training); total_loss = 0.0; total_n = 0; y_true, probs = [], []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for ids, lengths, labels in loader:
            ids = ids.to(device); lengths = lengths.to(device); labels = labels.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(ids, lengths); loss = criterion(logits, labels)
            if training:
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            total_loss += float(loss.item()) * len(labels); total_n += len(labels)
            probs.extend(torch.sigmoid(logits.detach()).cpu().numpy().tolist()); y_true.extend(labels.detach().cpu().numpy().astype(int).tolist())
    probs = np.asarray(probs); preds = (probs >= 0.5).astype(int); metrics = binary_metrics(y_true, preds, probs)
    return total_loss / max(total_n, 1), metrics, probs

def save_training_curve(history: list[dict], path: Path) -> None:
    h = pd.DataFrame(history); fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(h.epoch, h.train_loss, marker="o", label="train loss"); axes[0].plot(h.epoch, h.val_loss, marker="o", label="val loss")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("BCE loss"); axes[0].grid(alpha=.3); axes[0].legend()
    axes[1].plot(h.epoch, h.train_accuracy, marker="o", label="train acc"); axes[1].plot(h.epoch, h.val_accuracy, marker="o", label="val acc")
    axes[1].plot(h.epoch, h.train_f1_macro, marker="s", linestyle="--", label="train macro-F1"); axes[1].plot(h.epoch, h.val_f1_macro, marker="s", linestyle="--", label="val macro-F1")
    axes[1].set_title("Accuracy and Macro-F1"); axes[1].set_xlabel("Epoch"); axes[1].set_ylim(0.5, 1.0); axes[1].grid(alpha=.3); axes[1].legend(fontsize=8)
    fig.suptitle("Embedding + LSTM training history (validation-only model selection)"); fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)

def train_lstm(cfg: dict, root: Path = ROOT, logger: logging.Logger | None = None) -> dict:
    root = Path(root); logger = logger or logging.getLogger(__name__)
    out_dir = root / cfg["output_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["seed"]); set_seed(seed); torch.set_num_threads(int(cfg["training"].get("num_threads", 8)))
    train, val, data_meta = load_dataset(root=root, allow_test=False)
    logger.info("Loaded frozen Stage-2 data: train=%d val=%d; test not returned/evaluated", len(train), len(val))
    vocab, vocab_stats = build_vocabulary(train["review"].tolist(), min_freq=int(cfg["vocab"]["min_freq"]), max_size=int(cfg["vocab"]["max_size"]))
    max_len = int(cfg["vocab"]["max_len"])
    train_ids, train_lens, train_raw_lens = encode_texts(train["review"].tolist(), vocab, max_len)
    val_ids, val_lens, val_raw_lens = encode_texts(val["review"].tolist(), vocab, max_len)
    vocab_stats["token_length_train"] = _length_summary(train_raw_lens); vocab_stats["token_length_val"] = _length_summary(val_raw_lens)
    vocab_stats["train_coverage_at_max_len"] = float(np.mean(np.asarray(train_raw_lens) <= max_len)); vocab_stats["val_coverage_at_max_len"] = float(np.mean(np.asarray(val_raw_lens) <= max_len))
    vocab.save(out_dir / "vocab.json")
    logger.info("Vocab size=%d; token coverage in train=%.4f; length coverage train=%.4f val=%.4f", len(vocab), vocab_stats["token_coverage_in_train"], vocab_stats["train_coverage_at_max_len"], vocab_stats["val_coverage_at_max_len"])
    train_ds = EncodedReviewDataset(train_ids, train_lens, train["label"].astype(int).to_numpy()); val_ds = EncodedReviewDataset(val_ids, val_lens, val["label"].astype(int).to_numpy())
    mcfg = cfg["model"]; tcfg = cfg["training"]
    model = LSTMClassifier(len(vocab), int(mcfg["embedding_dim"]), int(mcfg["hidden_dim"]), int(mcfg.get("num_layers", 1)), float(mcfg.get("dropout", 0.3)))
    criterion = nn.BCEWithLogitsLoss(); optimizer = torch.optim.Adam(model.parameters(), lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg.get("weight_decay", 0.0)))
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, collate_fn=collate_batch, generator=g, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, collate_fn=collate_batch, num_workers=0)
    history = []; best = {"f1_macro": -1.0, "val_loss": float("inf"), "epoch": 0}; bad_epochs = 0; started = time.time(); checkpoint_path = out_dir / "model.pt"
    for epoch in range(1, int(tcfg["max_epochs"]) + 1):
        t0 = time.time(); train_loss, train_m, _ = _run_epoch(model, train_loader, criterion, optimizer, torch.device("cpu"), True); val_loss, val_m, val_probs = _run_epoch(model, val_loader, criterion, optimizer, torch.device("cpu"), False); epoch_s = time.time() - t0
        row = {"epoch": epoch, "learning_rate": float(optimizer.param_groups[0]["lr"]), "train_loss": float(train_loss), "train_accuracy": train_m["accuracy"], "train_f1_macro": train_m["f1_macro"], "train_f1_positive": train_m["f1_positive"], "val_loss": float(val_loss), "val_accuracy": val_m["accuracy"], "val_precision_positive": val_m["precision_positive"], "val_recall_positive": val_m["recall_positive"], "val_f1_positive": val_m["f1_positive"], "val_f1_macro": val_m["f1_macro"], "val_roc_auc": val_m.get("roc_auc"), "epoch_seconds": float(epoch_s)}
        history.append(row); logger.info("epoch %02d train_loss=%.5f val_loss=%.5f val_acc=%.5f val_f1_macro=%.5f val_f1_pos=%.5f time=%.1fs", epoch, train_loss, val_loss, val_m["accuracy"], val_m["f1_macro"], val_m["f1_positive"], epoch_s)
        improved = val_m["f1_macro"] > best["f1_macro"] + 1e-7 or (abs(val_m["f1_macro"] - best["f1_macro"]) <= 1e-7 and val_loss < best["val_loss"])
        if improved:
            best = {"f1_macro": float(val_m["f1_macro"]), "val_loss": float(val_loss), "epoch": int(epoch), "metrics": val_m}; bad_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "vocab_size": len(vocab), "embedding_dim": int(mcfg["embedding_dim"]), "hidden_dim": int(mcfg["hidden_dim"]), "num_layers": int(mcfg.get("num_layers", 1)), "dropout": float(mcfg.get("dropout", 0.3))}, checkpoint_path)
        else:
            bad_epochs += 1
            if bad_epochs >= int(tcfg["early_stopping_patience"]):
                logger.info("Early stopping after %d epochs without val macro-F1 improvement", bad_epochs); break
    total_s = time.time() - started
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True); model.load_state_dict(saved["model_state_dict"]); model.eval()
    _, final_m, final_probs = _run_epoch(model, val_loader, criterion, None, torch.device("cpu"), False)
    final_pred = (final_probs >= 0.5).astype(int)
    pred_df = pd.DataFrame({"source_record": val["source_record"].astype(int), "category": val["category"], "label": val["label"].astype(int), "prediction": final_pred, "positive_probability": final_probs})
    pred_df.to_csv(out_dir / "val_predictions.csv", index=False, encoding="utf-8")
    hist_df = pd.DataFrame(history); hist_df.to_csv(out_dir / "training_history.csv", index=False, encoding="utf-8"); hist_df.to_csv(root / "experiments/history/embedding_lstm_history.csv", index=False, encoding="utf-8")
    save_training_curve(history, out_dir / "training_curve.png")
    final_m = dict(final_m); final_m.update({"split": "val", "selection_metric": "f1_macro", "selected_epoch": int(best["epoch"])})
    write_json(out_dir / "metrics_validation.json", final_m); write_json(root / "experiments/validation/embedding_lstm_metrics.json", final_m)
    resolved = {"experiment": cfg["experiment_name"], "stage": 2, "seed": seed, "data": data_meta, "vocab": dict(cfg["vocab"], **vocab_stats), "model": mcfg, "training": tcfg, "actual_epochs": len(history), "best_epoch": int(best["epoch"]), "best_val_loss": float(best["val_loss"]), "selection_metric": "f1_macro", "test_set_used": False, "total_train_seconds": float(total_s), "artifacts": ["model.pt", "vocab.json", "training_history.csv", "training_curve.png", "val_predictions.csv", "metrics_validation.json"]}
    resolved["model_sha256"] = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(); resolved["vocab_sha256"] = hashlib.sha256((out_dir / "vocab.json").read_bytes()).hexdigest()
    write_json(out_dir / "resolved_config.json", resolved); write_json(root / "experiments/environment/embedding_lstm_environment.json", collect_environment())
    smoke = predict_texts_from_artifact(out_dir, SMOKE_TEXTS); write_json(out_dir / "smoke_predictions.json", {"source": "handcrafted_non_test_examples", "predictions": smoke})
    logger.info("Saved Embedding + LSTM artifacts to %s; best epoch=%d val macro-F1=%.6f total=%.1fs", out_dir, best["epoch"], final_m["f1_macro"], total_s)
    return {"metrics": final_m, "resolved_config": resolved, "history": history, "smoke": smoke}

@torch.no_grad()
def _predict_encoded(model, ids, lengths, batch_size=256):
    model.eval(); probs = []
    for start in range(0, len(ids), batch_size):
        batch = [(ids[i], lengths[i], 0.0) for i in range(start, min(start + batch_size, len(ids)))]; inp, lens, _ = collate_batch(batch); logits = model(inp, lens); probs.extend(torch.sigmoid(logits).cpu().numpy().tolist())
    return np.asarray(probs)

def load_inference_artifact(artifact_dir: Path):
    artifact_dir = Path(artifact_dir); resolved = read_json(artifact_dir / "resolved_config.json"); vocab = Vocabulary.load(artifact_dir / "vocab.json")
    m = resolved["model"]; checkpoint = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
    model = LSTMClassifier(int(checkpoint["vocab_size"]), int(checkpoint["embedding_dim"]), int(checkpoint["hidden_dim"]), int(checkpoint.get("num_layers", 1)), float(checkpoint.get("dropout", 0.3))); model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    return model, vocab, int(resolved["vocab"]["max_len"])

def predict_texts_from_artifact(artifact_dir: Path, texts: list[str]) -> list[dict]:
    model, vocab, max_len = load_inference_artifact(Path(artifact_dir)); ids, lengths, _ = encode_texts(texts, vocab, max_len); probs = _predict_encoded(model, ids, lengths); preds = (probs >= 0.5).astype(int)
    return [{"text": text, "prediction": int(y), "label": "正面" if int(y) == 1 else "负面", "positive_probability": float(p)} for text, y, p in zip(texts, preds, probs)]
