from __future__ import annotations
import json, logging, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import load_dataset, ROOT
from .metrics import binary_metrics
from .text import normalize_review
from .utils import collect_environment, set_seed, write_json

SMOKE_TEXTS = [
    "这个商品质量很好，物流也很快，非常满意。",
    "质量太差了，用了一天就坏了，非常失望。",
]

def build_pipeline(cfg: dict) -> Pipeline:
    v = cfg["vectorizer"]; c = cfg["classifier"]
    vectorizer = TfidfVectorizer(
        analyzer=v["analyzer"], ngram_range=tuple(v["ngram_range"]), min_df=v["min_df"],
        max_features=v["max_features"], sublinear_tf=v["sublinear_tf"], dtype=np.float32,
    )
    clf = LinearSVC(C=float(c["C"]), max_iter=int(c["max_iter"]), tol=float(c["tol"]), random_state=int(cfg["seed"]))
    return Pipeline([("tfidf", vectorizer), ("svm", clf)])

def predict_texts(pipeline: Pipeline, texts: list[str]) -> list[dict]:
    texts = [normalize_review(t) for t in texts]
    labels = pipeline.predict(texts); scores = pipeline.decision_function(texts)
    return [{"text": t, "prediction": int(y), "label": "正面" if int(y) == 1 else "负面", "decision_score": float(s)} for t, y, s in zip(texts, labels, scores)]

def train_tfidf_svm(cfg: dict, root: Path = ROOT, logger: logging.Logger | None = None) -> dict:
    root = Path(root); logger = logger or logging.getLogger(__name__)
    out_dir = root / cfg["output_dir"]; out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(cfg["seed"]))
    train, val, data_meta = load_dataset(root=root, allow_test=False)
    logger.info("Loaded frozen Stage-2 data: train=%d val=%d; test not returned/evaluated", len(train), len(val))
    X_train = train["review"].astype(str).tolist(); y_train = train["label"].astype(int).to_numpy()
    X_val = val["review"].astype(str).tolist(); y_val = val["label"].astype(int).to_numpy()
    grid_rows = []; candidates = []; started = time.time()
    for C in cfg["classifier"]["C_grid"]:
        one = dict(cfg); one["classifier"] = dict(cfg["classifier"]); one["classifier"]["C"] = float(C)
        pipe = build_pipeline(one); t0 = time.time(); pipe.fit(X_train, y_train); fit_s = time.time() - t0
        pred = pipe.predict(X_val); score = pipe.decision_function(X_val); metrics = binary_metrics(y_val, pred, score)
        row = {"C": float(C), "fit_seconds": float(fit_s), "n_features": int(len(pipe.named_steps["tfidf"].vocabulary_)), "accuracy": metrics["accuracy"], "precision_positive": metrics["precision_positive"], "recall_positive": metrics["recall_positive"], "f1_positive": metrics["f1_positive"], "f1_macro": metrics["f1_macro"], "roc_auc": metrics.get("roc_auc")}
        grid_rows.append(row); candidates.append((pipe, dict(cfg, classifier=one["classifier"]), metrics, pred, score))
        logger.info("C=%.3f val accuracy=%.6f macro_f1=%.6f f1_pos=%.6f fit=%.2fs", C, metrics["accuracy"], metrics["f1_macro"], metrics["f1_positive"], fit_s)
    best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][2]["f1_macro"], candidates[i][2]["f1_positive"], candidates[i][2]["accuracy"], -candidates[i][1]["classifier"]["C"]))
    best_pipe, best_cfg, best_metrics, best_pred, best_score = candidates[best_idx]
    best_metrics = dict(best_metrics); best_metrics.update({"split": "val", "selection_metric": "f1_macro", "selected_C": best_cfg["classifier"]["C"]})
    model_path = out_dir / "model.joblib"; joblib.dump(best_pipe, model_path, compress=3)
    pred_df = pd.DataFrame({"source_record": val["source_record"].astype(int), "category": val["category"], "label": y_val, "prediction": best_pred.astype(int), "decision_score": best_score.astype(float)})
    pred_df.to_csv(out_dir / "val_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame(grid_rows).to_csv(out_dir / "validation_grid.csv", index=False, encoding="utf-8")
    reloaded = joblib.load(model_path); smoke = predict_texts(reloaded, SMOKE_TEXTS)
    total_s = time.time() - started
    resolved = {"experiment": cfg["experiment_name"], "stage": 2, "seed": int(cfg["seed"]), "data": data_meta, "vectorizer": best_cfg["vectorizer"], "classifier": best_cfg["classifier"], "selection": {"metric": "f1_macro", "validation_grid": grid_rows, "selected_C": best_cfg["classifier"]["C"]}, "test_set_used": False, "fit_seconds_total": float(total_s), "model_file": "model.joblib", "model_sha256": None}
    import hashlib
    resolved["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    write_json(out_dir / "resolved_config.json", resolved); write_json(out_dir / "metrics_validation.json", best_metrics)
    write_json(out_dir / "smoke_predictions.json", {"source": "handcrafted_non_test_examples", "predictions": smoke})
    write_json(root / "experiments/validation/tfidf_svm_metrics.json", best_metrics)
    write_json(root / "experiments/environment/tfidf_svm_environment.json", collect_environment())
    logger.info("Saved TF-IDF + SVM artifacts to %s; selected C=%s", out_dir, best_cfg["classifier"]["C"])
    return {"metrics": best_metrics, "resolved_config": resolved, "grid": grid_rows, "smoke": smoke}

