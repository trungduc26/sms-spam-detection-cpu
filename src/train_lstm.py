import copy
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import (
    SEED, best_threshold, class_weight_spam, load_splits,
    report_and_log, save_probs, seed_all,
)

MAX_LEN = 100
BATCH_SIZE = 64
EPOCHS = 8
LR = 1e-3
MIN_FREQ = 2


def tokenize(text: str) -> list[str]:
    return str(text).split()


class SpamDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.seqs = [self.encode(t, vocab) for t in texts]
        self.labels = list(labels)

    @staticmethod
    def encode(text, vocab):
        ids = [vocab.get(tok, 1) for tok in tokenize(text)[:MAX_LEN]]
        if len(ids) < MAX_LEN:
            ids += [0] * (MAX_LEN - len(ids))
        return ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (torch.tensor(self.seqs[idx], dtype=torch.long),
                torch.tensor(self.labels[idx], dtype=torch.float32))


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(x))
        out, _ = self.lstm(emb)
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.fc(self.dropout(pooled)).squeeze(1)


def predict_probs(model, loader) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _ in loader:
            probs.extend(torch.sigmoid(model(x)).numpy().tolist())
    return np.array(probs, dtype=np.float32)


def main() -> None:
    seed_all(SEED)
    train_df, val_df, test_df = load_splits()

    counter = Counter()
    for t in train_df["text_nn"]:
        counter.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, freq in counter.items():
        if freq >= MIN_FREQ:
            vocab[tok] = len(vocab)

    train_ds = SpamDataset(train_df["text_nn"], train_df["y"], vocab)
    val_ds = SpamDataset(val_df["text_nn"], val_df["y"], vocab)
    test_ds = SpamDataset(test_df["text_nn"], test_df["y"], vocab)
    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    w = class_weight_spam(train_df["y"])
    model = LSTMClassifier(len(vocab))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([w]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    print(f"[BiLSTM] vocab={len(vocab)}, class_weight_spam={w:.2f}")

    yva = val_df["y"].to_numpy()
    best_f1, best_state, best_epoch = -1.0, None, 0
    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
        _, val_f1 = best_threshold(yva, predict_probs(model, val_loader))
        print(f"Epoch {epoch}/{EPOCHS} - loss: {total_loss / len(train_ds):.4f} - val spam F1: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_epoch, best_state = val_f1, epoch, copy.deepcopy(model.state_dict())
    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    print(f"[BiLSTM] chọn epoch {best_epoch} (val spam F1={best_f1:.4f})")

    val_probs = predict_probs(model, val_loader)
    t1 = time.perf_counter()
    test_probs = predict_probs(model, test_loader)
    infer_ms = (time.perf_counter() - t1) * 1000.0 / len(test_ds)

    save_probs("BiLSTM_PyTorch", val_probs, test_probs)
    report_and_log("BiLSTM_PyTorch", yva, val_probs, test_df["y"].to_numpy(),
                   test_probs, train_sec, infer_ms)


if __name__ == "__main__":
    main()