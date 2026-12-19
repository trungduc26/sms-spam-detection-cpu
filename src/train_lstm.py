import json
import random
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

MAX_LEN = 100
BATCH_SIZE = 64
EPOCHS = 6
LR = 1e-3
RESULTS_DIR = Path("results")


def seed_all(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tokenize(text: str) -> list[str]:
    return str(text).split()


class SpamDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.seqs = [self.encode(t, vocab) for t in texts]
        self.labels = list(labels)

    @staticmethod
    def encode(text: str, vocab: dict[str, int]) -> list[int]:
        ids = [vocab.get(tok, 1) for tok in tokenize(text)[:MAX_LEN]]
        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))
        return ids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return (
            torch.tensor(self.seqs[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 128, hidden_dim: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        masked_sum = (out * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        pooled = masked_sum / lengths
        return self.fc(self.dropout(pooled)).squeeze(1)


def predict_probs(model, loader, device: torch.device) -> np.ndarray:
    model.eval()
    probs_list = []
    with torch.no_grad():
        for x, _ in loader:
            logits = model(x.to(device))
            probs = torch.sigmoid(logits)
            probs_list.extend(probs.cpu().numpy().tolist())
    return np.array(probs_list, dtype=np.float32)


def best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.2, 0.9, 71):
        preds = (probs >= t).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(
            y_true, preds, pos_label=1, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1 = float(f1)
            best_t = float(t)
    return best_t, best_f1


def main() -> None:
    seed_all(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    train_df = pd.read_csv("data/train.csv").fillna({"text_nn": ""})
    val_df = pd.read_csv("data/val.csv").fillna({"text_nn": ""})
    test_df = pd.read_csv("data/test.csv").fillna({"text_nn": ""})

    counter = Counter()
    for t in train_df["text_nn"]:
        counter.update(tokenize(t))

    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.items():
        if freq >= 2:
            vocab[tok] = len(vocab)

    train_ds = SpamDataset(train_df["text_nn"], train_df["y"], vocab)
    val_ds = SpamDataset(val_df["text_nn"], val_df["y"], vocab)
    test_ds = SpamDataset(test_df["text_nn"], test_df["y"], vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    pos_count = max(1, int((train_df["y"] == 1).sum()))
    neg_count = max(1, int((train_df["y"] == 0).sum()))
    pos_weight = torch.tensor([min(neg_count / pos_count, 3.0)], dtype=torch.float32, device=device)

    model = LSTMClassifier(len(vocab)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {total_loss / len(train_ds):.4f}")
    train_sec = time.perf_counter() - t0

    val_probs = predict_probs(model, val_loader, device)
    thresh, val_f1 = best_threshold(val_df["y"].to_numpy(), val_probs)

    t1 = time.perf_counter()
    test_probs = predict_probs(model, test_loader, device)
    infer_ms = (time.perf_counter() - t1) * 1000.0 / len(test_ds)

    np.save(RESULTS_DIR / "BiLSTM_PyTorch_val_probs.npy", val_probs)
    np.save(RESULTS_DIR / "BiLSTM_PyTorch_test_probs.npy", test_probs)

    y_test = test_df["y"].to_numpy()
    preds = (test_probs >= thresh).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, pos_label=1, average="binary", zero_division=0
    )
    entry = {
        "model": "BiLSTM_PyTorch",
        "threshold": round(float(thresh), 4),
        "val_spam_f1": round(float(val_f1), 4),
        "spam_precision": round(float(precision), 4),
        "spam_recall": round(float(recall), 4),
        "spam_f1": round(float(f1), 4),
        "train_time_sec": round(float(train_sec), 4),
        "infer_ms_per_msg": round(float(infer_ms), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    with (RESULTS_DIR / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n=== BiLSTM_PyTorch (thresh={thresh:.2f}) ===")
    print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=4))
    print(f"Train: {train_sec:.3f}s | Latency: {infer_ms:.4f} ms/msg")


if __name__ == "__main__":
    main()