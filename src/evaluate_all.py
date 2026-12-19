import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
ROWS = []
with (RESULTS_DIR / "metrics.jsonl").open("r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            ROWS.append(json.loads(line))

df = pd.DataFrame(ROWS).drop_duplicates(subset=["model"], keep="last").reset_index(drop=True)
df.drop(columns=["confusion_matrix"]).to_csv(RESULTS_DIR / "summary.csv", index=False)
print(df.drop(columns=["confusion_matrix"]).to_string(index=False))

# 1. Biểu đồ Precision / Recall / F1 cho lớp spam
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
plt.savefig(RESULTS_DIR / "spam_metrics.png", dpi=200)
plt.close()

# 2. Confusion Matrix từng mô hình
n = len(df)
fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8))
if n == 1:
    axes = [axes]
for ax, row in zip(axes, df.to_dict(orient="records")):
    cm = np.array(row["confusion_matrix"])
    ax.imshow(cm, cmap="Blues")
    ax.set_title(row["model"], fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["ham", "spam"])
    ax.set_yticklabels(["ham", "spam"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "confusion_matrices.png", dpi=200)
plt.close()