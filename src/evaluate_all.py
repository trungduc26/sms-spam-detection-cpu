import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
METRICS_PATH = RESULTS_DIR / "metrics.jsonl"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not METRICS_PATH.exists():
        print("Chưa có results/metrics.jsonl.")
        return

    rows = []
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        print("results/metrics.jsonl đang rỗng.")
        return

    df = pd.DataFrame(rows).drop_duplicates(subset=["model"], keep="last")
    order = {"NaiveBayes": 0, "SVM": 1, "BiLSTM": 2, "Transformer": 3}
    df["_o"] = df["model"].map(lambda m: next((v for k, v in order.items() if m.startswith(k)), 9))
    df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)

    summary_df = df.drop(columns=["confusion_matrix"], errors="ignore")
    summary_df.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(summary_df.to_string(index=False))

    # Bảng Markdown để dán vào README
    cols = ["model", "spam_precision", "spam_recall", "spam_f1", "spam_pr_auc",
            "threshold", "train_time_sec", "infer_ms_per_msg"]
    cols = [c for c in cols if c in summary_df.columns]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in summary_df[cols].iterrows():
        md.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Biểu đồ Precision / Recall / F1 cho lớp spam
    x = np.arange(len(df))
    w = 0.25
    plt.figure(figsize=(10, 5))
    plt.bar(x - w, df["spam_precision"], width=w, label="Spam Precision")
    plt.bar(x, df["spam_recall"], width=w, label="Spam Recall")
    plt.bar(x + w, df["spam_f1"], width=w, label="Spam F1")
    plt.xticks(x, df["model"], rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("So sánh hiệu năng lớp Spam trên CPU")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "spam_metrics.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Confusion matrix từng mô hình
    valid_rows = [r for r in df.to_dict(orient="records") if r.get("confusion_matrix") is not None]
    if not valid_rows:
        return

    n = len(valid_rows)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, row in zip(axes, valid_rows):
        cm = np.array(row["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_title(row["model"], fontsize=9)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["ham", "spam"])
        ax.set_yticklabels(["ham", "spam"])
        thresh = cm.max() / 2.0 if cm.size else 0.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()