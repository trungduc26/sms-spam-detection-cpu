import subprocess
import sys
from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

for old in [RESULTS_DIR / "metrics.jsonl", *RESULTS_DIR.glob("*_probs.npy")]:
    old.unlink(missing_ok=True)

steps = [
    [sys.executable, "src/preprocess.py"],
    [sys.executable, "src/train_ml.py"],          # Naive Bayes + SVM
    [sys.executable, "src/train_lstm.py"],        # BiLSTM
    [sys.executable, "src/train_transformer.py", "--model_name", "prajjwal1/bert-tiny"],
    [sys.executable, "src/evaluate_all.py"],
    [sys.executable, "src/error_analysis.py"],
]

for cmd in steps:
    print("\n>>> Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)