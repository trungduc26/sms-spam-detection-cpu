from pathlib import Path

import numpy as np
import pandas as pd

from common import best_threshold

RESULTS_DIR = Path("results")
N_EXAMPLES = 5


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")
    y_val, y_test = val_df["y"].to_numpy(), test_df["y"].to_numpy()

    lines = []
    for val_file in sorted(RESULTS_DIR.glob("*_val_probs.npy")):
        prefix = val_file.name.replace("_val_probs.npy", "")
        test_file = RESULTS_DIR / f"{prefix}_test_probs.npy"
        if not test_file.exists():
            lines.append(f"[{prefix}] Bỏ qua: thiếu {test_file.name}")
            continue
        val_probs, test_probs = np.load(val_file), np.load(test_file)
        if len(val_probs) != len(y_val) or len(test_probs) != len(y_test):
            lines.append(f"[{prefix}] Bỏ qua: lệch kích thước với val/test hiện tại")
            continue

        th, _ = best_threshold(y_val, val_probs)
        preds = (test_probs >= th).astype(int)
        fp = np.where((y_test == 0) & (preds == 1))[0]
        fn = np.where((y_test == 1) & (preds == 0))[0]

        lines.append(f"[{prefix}] threshold={th:.2f} -> FP={len(fp)} (ham->spam), FN={len(fn)} (spam->ham)")
        lines.append("  False Positives (ham bị báo nhầm là spam):")
        for i in fp[np.argsort(-test_probs[fp])][:N_EXAMPLES]:
            lines.append(f"    - ({test_probs[i]:.3f}) {test_df.iloc[i]['text_raw']}")
        lines.append("  False Negatives (spam bị bỏ sót):")
        for i in fn[np.argsort(test_probs[fn])][:N_EXAMPLES]:
            lines.append(f"    - ({test_probs[i]:.3f}) {test_df.iloc[i]['text_raw']}")
        lines.append("")

    if not lines:
        lines.append("Chưa có file *_val_probs.npy nào.")
    (RESULTS_DIR / "error_analysis.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()