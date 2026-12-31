from __future__ import annotations
import hashlib, json, logging, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from .data import ROOT, load_dataset
from .metrics import binary_metrics
from .utils import read_json, write_json
from .classical import predict_texts as predict_svm
from .lstm import load_inference_artifact, encode_texts, _predict_encoded
from .bilstm import load_bilstm_artifact
from .lstm import _predict_encoded as _predict_lstm_encoded

MODELS = ["tfidf_svm", "embedding_lstm", "embedding_bilstm", "embedding_bilstm_attention"]
DISPLAY = {
    "tfidf_svm": "TF-IDF + SVM", "embedding_lstm": "Embedding + LSTM",
    "embedding_bilstm": "Embedding + BiLSTM", "embedding_bilstm_attention": "BiLSTM + Attention",
}

def _bootstrap_macro_f1_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed); y_true = np.asarray(y_true); y_pred = np.asarray(y_pred); n = len(y_true); vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n); vals[b] = f1_score(y_true[idx], y_pred[idx], average="macro")
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def _score_svm(model, texts):
    labels = model.predict(texts); return labels.astype(int), model.decision_function(texts).astype(float), "decision_score"

@torch.no_grad()
def _score_lstm(root, texts):
    artifact = root / "artifacts/embedding_lstm"; model, vocab, max_len = load_inference_artifact(artifact); ids, lengths, _ = encode_texts(texts, vocab, max_len)
    probs = _predict_lstm_encoded(model, ids, lengths); return (probs >= 0.5).astype(int), probs.astype(float), "positive_probability"

@torch.no_grad()
def _score_bilstm(root, texts, artifact_name):
    artifact = root / "artifacts" / artifact_name; model, vocab, max_len = load_bilstm_artifact(artifact); ids, lengths, _ = encode_texts(texts, vocab, max_len)
    probs = _predict_encoded(model, ids, lengths); return (probs >= 0.5).astype(int), probs.astype(float), "positive_probability"

def _sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def evaluate_final_test(root: Path = ROOT, logger: logging.Logger | None = None, n_boot: int = 2000) -> dict:
    root = Path(root); logger = logger or logging.getLogger(__name__); out = root / "experiments/test"; out.mkdir(parents=True, exist_ok=True); fig = root / "experiments/figures"; fig.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "final_evaluation_manifest.json"
    if manifest_path.exists(): raise RuntimeError("Final test evaluation manifest already exists; do not rerun for tuning/model selection.")
    started = time.time(); df, data_meta = load_dataset(root=root, allow_test=True); test = df[df["split"] == "test"].copy().reset_index(drop=True)
    if len(test) != 5253 or int((test.label == 1).sum()) != 2657: raise RuntimeError("Unexpected frozen test distribution")
    logger.info("Final frozen test set opened ONCE for evaluation: n=%d pos=%d neg=%d", len(test), int((test.label == 1).sum()), int((test.label == 0).sum()))
    texts = test["review"].astype(str).tolist(); y = test["label"].astype(int).to_numpy(); combined = test[["source_record", "category", "label", "review"]].copy(); summary = []; category_rows = []
    for name in MODELS:
        artifact = root / "artifacts" / name; resolved = read_json(artifact / "resolved_config.json"); expected_model_sha = resolved["model_sha256"]; actual_model_file = artifact / ("model.joblib" if name == "tfidf_svm" else "model.pt")
        if _sha256(actual_model_file) != expected_model_sha: raise RuntimeError(f"Frozen model hash mismatch for {name}")
        if name == "tfidf_svm": model = joblib.load(actual_model_file); pred, score, score_name, sec = None, None, None, None
        # inference branches timed below
        t0 = time.time()
        if name == "tfidf_svm": pred, score, score_name = _score_svm(model, texts)
        elif name == "embedding_lstm": pred, score, score_name = _score_lstm(root, texts)
        else: pred, score, score_name = _score_bilstm(root, texts, name)
        infer_s = time.time() - t0
        m = binary_metrics(y, pred, score); ci = _bootstrap_macro_f1_ci(y, pred, n_boot=n_boot, seed=42); m.update({"split": "test", "model": name, "bootstrap_macro_f1_ci95": ci, "inference_seconds": float(infer_s)})
        write_json(artifact / "metrics_test.json", m)
        pred_df = pd.DataFrame({"source_record": test["source_record"].astype(int), "category": test["category"], "label": y, "prediction": pred.astype(int), score_name: score}); pred_df.to_csv(artifact / "test_predictions.csv", index=False, encoding="utf-8")
        combined[f"{name}_pred"] = pred.astype(int); combined[f"{name}_score"] = score.astype(float); summary.append({"model": name, "display_name": DISPLAY[name], "accuracy": m["accuracy"], "precision_positive": m["precision_positive"], "recall_positive": m["recall_positive"], "f1_positive": m["f1_positive"], "f1_macro": m["f1_macro"], "f1_weighted": m["f1_weighted"], "roc_auc": m.get("roc_auc"), "average_precision": m.get("average_precision"), "tn": m["confusion_matrix"]["tn"], "fp": m["confusion_matrix"]["fp"], "fn": m["confusion_matrix"]["fn"], "tp": m["confusion_matrix"]["tp"], "macro_f1_ci95_low": ci[0], "macro_f1_ci95_high": ci[1], "inference_seconds": infer_s, "model_sha256": expected_model_sha})
        for cat, g in zip(test["category"].unique(), [test[test.category == c] for c in test.category.unique()]):
            idx = g.index.to_numpy(); cm = binary_metrics(g.label.to_numpy(), pred[idx], score[idx]); row = {"model": name, "category": cat, "n": len(g), "positive": int((g.label == 1).sum()), "negative": int((g.label == 0).sum()), "accuracy": cm["accuracy"], "precision_positive": cm["precision_positive"], "recall_positive": cm["recall_positive"], "f1_positive": cm["f1_positive"], "f1_macro": cm["f1_macro"], "roc_auc": cm.get("roc_auc")}; category_rows.append(row)
        logger.info("%s: acc=%.6f macro_f1=%.6f f1_pos=%.6f auc=%.6f inference=%.2fs", DISPLAY[name], m["accuracy"], m["f1_macro"], m["f1_positive"], m.get("roc_auc", float("nan")), infer_s)
    summary_df = pd.DataFrame(summary); summary_df.to_csv(out / "model_comparison_test.csv", index=False, encoding="utf-8"); summary_df.to_csv(root / "experiments/validation/model_comparison_test.csv", index=False, encoding="utf-8")
    category_df = pd.DataFrame(category_rows); category_df.to_csv(out / "per_category_metrics_test.csv", index=False, encoding="utf-8")
    dist = test.groupby("category").agg(total=("label", "size"), positive=("label", "sum")).reset_index(); dist["negative"] = dist["total"] - dist["positive"]; dist["positive_rate"] = dist["positive"] / dist["total"]; dist.to_csv(out / "test_category_distribution.csv", index=False, encoding="utf-8-sig")
    combined.to_csv(out / "test_predictions_all_models.csv", index=False, encoding="utf-8")
    err_cols = [f"{m}_pred" for m in MODELS]; correct = pd.DataFrame({m: combined[f"{m}_pred"].to_numpy() == y for m in MODELS}); combined["error_count"] = (~correct).sum(axis=1)
    errors = combined[combined.error_count > 0].copy(); errors.to_csv(out / "error_analysis_all_test.csv", index=False, encoding="utf-8")
    patterns = correct.apply(lambda r: "|".join([m for m in MODELS if not r[m]]) if not r.all() else "ALL_CORRECT", axis=1).value_counts().reset_index(); patterns.columns = ["wrong_models", "count"]; patterns.to_csv(out / "error_overlap_patterns_test.csv", index=False, encoding="utf-8")
    # Attention vs BiLSTM paired comparison: accuracy/McNemar and paired bootstrap Macro-F1 difference.
    ba = correct["embedding_bilstm"].to_numpy(); aa = correct["embedding_bilstm_attention"].to_numpy(); b = int(np.sum(ba & ~aa)); c = int(np.sum(~ba & aa)); both_correct = int(np.sum(ba & aa)); both_wrong = int(np.sum(~ba & ~aa)); p = float(binomtest(b, b + c, 0.5).pvalue) if (b + c) else 1.0
    yp_b = combined["embedding_bilstm_pred"].to_numpy(); yp_a = combined["embedding_bilstm_attention_pred"].to_numpy(); rng = np.random.default_rng(42); diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(y), len(y)); diffs[i] = f1_score(y[idx], yp_a[idx], average="macro") - f1_score(y[idx], yp_b[idx], average="macro")
    att_cmp = {"models": ["embedding_bilstm", "embedding_bilstm_attention"], "both_correct": both_correct, "both_wrong": both_wrong, "bilstm_correct_attention_wrong": b, "bilstm_wrong_attention_correct": c, "mcnemar_exact_two_sided_p_accuracy": p, "macro_f1_diff_attention_minus_bilstm": float(np.mean(diffs)), "macro_f1_diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], "n_bootstrap": n_boot}
    write_json(out / "attention_effect_test.json", att_cmp)
    _plot_model_comparison(summary_df, fig / "model_comparison_test.png"); _plot_confusion_matrices(summary_df, fig / "confusion_matrices_test.png"); _plot_category_heatmap(category_df, fig / "per_category_macro_f1_test.png")
    manifest = {"stage": 4, "evaluation": "final_test", "evaluated_once": True, "hyperparameters_frozen_before_test": True, "no_tuning_on_test": True, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_seconds": time.time() - started, "data": data_meta, "test_distribution": {"n": len(test), "positive": int((test.label == 1).sum()), "negative": int((test.label == 0).sum())}, "model_hashes": {r["model"]: r["model_sha256"] for r in summary}, "bootstrap_replicates": n_boot, "outputs": ["model_comparison_test.csv", "per_category_metrics_test.csv", "test_category_distribution.csv", "test_predictions_all_models.csv", "error_analysis_all_test.csv", "error_overlap_patterns_test.csv", "attention_effect_test.json"]}
    write_json(manifest_path, manifest); logger.info("Final test evaluation complete in %.2fs", time.time() - started); return {"summary": summary, "attention": att_cmp, "manifest": manifest}

def _setup_cn_font():
    p = Path(r"C:\Windows\Fonts\msyh.ttc")
    if p.exists(): fm.fontManager.addfont(str(p)); return fm.FontProperties(fname=str(p)).get_name()
    return "DejaVu Sans"

def _plot_model_comparison(df, path):
    font = _setup_cn_font(); metrics = [("accuracy", "Accuracy"), ("f1_macro", "Macro-F1"), ("f1_positive", "Positive F1"), ("roc_auc", "ROC-AUC")]; labels = ["TF-IDF+SVM", "LSTM", "BiLSTM", "BiLSTM+Attn"]; x = np.arange(len(metrics)); w = .19; colors = ["#4F8FBD", "#D9867C", "#6FA36F", "#8E72B5"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (_, row) in enumerate(df.iterrows()):
        vals = [row[k] for k, _ in metrics]; ax.bar(x + (i - 1.5) * w, vals, w, label=labels[i], color=colors[i])
    ax.set_xticks(x); ax.set_xticklabels([n for _, n in metrics]); ax.set_ylim(.90, 1.0); ax.set_ylabel("Score"); ax.set_title("Final test: model comparison"); ax.grid(axis="y", alpha=.25); ax.legend(ncol=4, fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(.5, -.25)); fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def _plot_confusion_matrices(df, path):
    _setup_cn_font(); fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.8)); titles = ["TF-IDF + SVM", "Embedding + LSTM", "Embedding + BiLSTM", "BiLSTM + Attention"]
    for i, ((_, r), ax, title) in enumerate(zip(df.iterrows(), axes.ravel(), titles)):
        mat = np.array([[r.tn, r.fp], [r.fn, r.tp]]); ax.imshow(mat, cmap="Blues"); ax.set_title(title, fontsize=11); ax.set_xticks([0,1]); ax.set_yticks([0,1]); ax.set_xticklabels(["Pred 0", "Pred 1"]); ax.set_yticklabels(["True 0", "True 1"])
        for r0 in range(2):
            for c0 in range(2): ax.text(c0, r0, f"{int(mat[r0,c0])}", ha="center", va="center", color="white" if mat[r0,c0] > mat.max()*.55 else "black", fontsize=11, fontweight="bold")
    fig.suptitle("Final test confusion matrices", fontsize=14); fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)

def _plot_category_heatmap(cat_df, path):
    font = _setup_cn_font(); cats = list(dict.fromkeys(cat_df.category)); models = MODELS; disp = ["TF-IDF+SVM", "LSTM", "BiLSTM", "BiLSTM+Attn"]; pivot = cat_df.pivot(index="model", columns="category", values="f1_macro").reindex(index=models, columns=cats)
    fig, ax = plt.subplots(figsize=(10.5, 3.9)); im = ax.imshow(pivot.values, cmap="YlGnBu", vmin=.72, vmax=1.0, aspect="auto"); ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontproperties=fm.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc") if Path(r"C:\Windows\Fonts\msyh.ttc").exists() else None, fontsize=9); ax.set_yticks(range(len(models))); ax.set_yticklabels(disp); ax.set_title("Final test Macro-F1 by product category")
    for i in range(len(models)):
        for j in range(len(cats)): ax.text(j, i, f"{pivot.values[i,j]:.3f}", ha="center", va="center", fontsize=8, color="white" if pivot.values[i,j] > .9 else "black")
    fig.colorbar(im, ax=ax, fraction=.025, pad=.02); fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)
