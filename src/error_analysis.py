from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

RESULTS_DIR = Path("results")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")

    y_val = val_df["y"].to_numpy()
    y_test = test_df["y"].to_numpy()

    prob_files = sorted(RESULTS_DIR.glob("*_val_probs.npy"))
    report_lines = []

    for val_file in prob_files:
        prefix = val_file.name.replace("_val_probs.npy", "")
        test_file = RESULTS_DIR / f"{prefix}_test_probs.npy"
        if not test_file.exists():
            report_lines.append(f"[{prefix}] Bỏ qua: thiếu {test_file.name}")
            continue

        val_probs = np.load(val_file)
        test_probs = np.load(test_file)

        if len(val_probs) != len(y_val) or len(test_probs) != len(y_test):
            report_lines.append(
                f"[{prefix}] Bỏ qua: lệch kích thước (val={len(val_probs)}/{len(y_val)}, "
                f"test={len(test_probs)}/{len(y_test)})"
            )
            continue

        best_th, best_f1 = 0.5, -1.0
        for th in np.linspace(0.1, 0.9, 81):
            _, _, f1, _ = precision_recall_fscore_support(
                y_val, (val_probs >= th).astype(int), pos_label=1, average="binary", zero_division=0
            )
            if f1 > best_f1:
                best_f1, best_th = float(f1), float(th)

        preds = (test_probs >= best_th).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_test, preds, pos_label=1, average="binary", zero_division=0
        )

        fp_all = np.where((y_test == 0) & (preds == 1))[0]
        fn_all = np.where((y_test == 1) & (preds == 0))[0]

        report_lines.append(
            f"[{prefix}] best_val_th={best_th:.2f} -> test P={p:.4f}, R={r:.4f}, F1={f1:.4f} "
            f"(FP={len(fp_all)}, FN={len(fn_all)})"
        )

        report_lines.append("  False Positives (ham -> spam):")
        for i in fp_all[:5]:
            report_lines.append(f"    - ({test_probs[i]:.3f}) {test_df.iloc[i]['text_raw']}")

        report_lines.append("  False Negatives (spam -> ham):")
        for i in fn_all[:5]:
            report_lines.append(f"    - ({test_probs[i]:.3f}) {test_df.iloc[i]['text_raw']}")

    if not report_lines:
        report_lines.append("Chưa có file *_val_probs.npy nào.")

    out_txt = RESULTS_DIR / "error_analysis.txt"
    out_txt.write_text("\n".join(report_lines), encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()