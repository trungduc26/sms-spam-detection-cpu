import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

SEED = 42
RESULTS_DIR = Path("results")
METRICS_PATH = RESULTS_DIR / "metrics.jsonl"
THRESHOLDS = np.linspace(0.05, 0.95, 91)
MAX_CLASS_WEIGHT = 3.0


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_splits():
    dfs = []
    for name in ("train", "val", "test"):
        df = pd.read_csv(f"data/{name}.csv")
        for col in ("text_raw", "text_ml", "text_nn"):
            df[col] = df[col].fillna("").astype(str)
        dfs.append(df)
    return dfs[0], dfs[1], dfs[2]


def class_weight_spam(y_train) -> float:
    y_train = np.asarray(y_train)
    pos = max(1, int((y_train == 1).sum()))
    neg = max(1, int((y_train == 0).sum()))
    return float(min(neg / pos, MAX_CLASS_WEIGHT))


def best_threshold(y_true, probs):
    """Chọn ngưỡng cho F1 lớp spam cao nhất; hòa thì lấy ngưỡng gần 0.5."""
    y_true = np.asarray(y_true)
    scores = []
    for t in THRESHOLDS:
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, (probs >= t).astype(int), pos_label=1, average="binary", zero_division=0
        )
        scores.append(float(f1))
    scores = np.array(scores)
    cand = np.where(scores >= scores.max() - 1e-9)[0]
    idx = cand[np.argmin(np.abs(THRESHOLDS[cand] - 0.5))]
    return float(THRESHOLDS[idx]), float(scores[idx])


def save_probs(name, val_probs, test_probs) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / f"{name}_val_probs.npy", np.asarray(val_probs, dtype=np.float32))
    np.save(RESULTS_DIR / f"{name}_test_probs.npy", np.asarray(test_probs, dtype=np.float32))


def report_and_log(name, y_val, val_probs, y_test, test_probs, train_sec, infer_ms):
    y_val, y_test = np.asarray(y_val), np.asarray(y_test)
    val_probs, test_probs = np.asarray(val_probs), np.asarray(test_probs)

    thresh, val_f1 = best_threshold(y_val, val_probs)
    preds = (test_probs >= thresh).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, pos_label=1, average="binary", zero_division=0
    )
    entry = {
        "model": name,
        "threshold": round(thresh, 4),
        "val_spam_f1": round(val_f1, 4),
        "spam_precision": round(float(precision), 4),
        "spam_recall": round(float(recall), 4),
        "spam_f1": round(float(f1), 4),
        "spam_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "train_time_sec": round(float(train_sec), 4),
        "infer_ms_per_msg": round(float(infer_ms), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n=== {name} (threshold={thresh:.2f}, chọn trên val) ===")
    print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=4))
    print(f"Train: {train_sec:.3f}s | Latency: {infer_ms:.4f} ms/msg")
    return entry