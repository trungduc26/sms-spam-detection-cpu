import subprocess
import sys
from pathlib import Path

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
metrics_file = RESULTS_DIR / "metrics.jsonl"
if metrics_file.exists():
    metrics_file.unlink()

steps = [
    [sys.executable, "src/preprocess.py"],
    [sys.executable, "src/train_ml.py"],
    [sys.executable, "src/train_lstm.py"],
    [sys.executable, "src/train_transformer.py", "--model_name", "prajjwal1/bert-tiny", "--epochs", "3", "--batch_size", "16"],
    [sys.executable, "src/evaluate_all.py"],
    [sys.executable, "src/error_analysis.py"],
]

for cmd in steps:
    print("\n>>> Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)