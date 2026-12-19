import argparse
import copy
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertTokenizerFast

from common import (
    SEED, best_threshold, class_weight_spam, load_splits,
    report_and_log, save_probs, seed_all,
)


class HFSpamDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception as e:
        print(f"[warn] AutoTokenizer lỗi ({type(e).__name__}), thử BertTokenizerFast...")
    try:
        return BertTokenizerFast.from_pretrained(model_name)
    except Exception:
        print("[warn] Dùng vocab của bert-base-uncased (tương thích với bert-tiny).")
        return BertTokenizerFast.from_pretrained("bert-base-uncased")


def predict_probs(model, loader) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            kwargs = {k: v for k, v in batch.items() if k != "labels"}
            logits = model(**kwargs).logits
            probs.extend(torch.softmax(logits, dim=-1)[:, 1].numpy().tolist())
    return np.array(probs, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="prajjwal1/bert-tiny")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    seed_all(args.seed)
    train_df, val_df, test_df = load_splits()
    tokenizer = load_tokenizer(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    train_ds = HFSpamDataset(train_df["text_nn"], train_df["y"], tokenizer, args.max_len)
    val_ds = HFSpamDataset(val_df["text_nn"], val_df["y"], tokenizer, args.max_len)
    test_ds = HFSpamDataset(test_df["text_nn"], test_df["y"], tokenizer, args.max_len)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    w = class_weight_spam(train_df["y"])
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, w]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    print(f"[{args.model_name}] class_weight_spam={w:.2f}, lr={args.lr}")

    yva = val_df["y"].to_numpy()
    best_f1, best_state, best_epoch = -1.0, None, 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            kwargs = {k: v for k, v in batch.items() if k != "labels"}
            loss = criterion(model(**kwargs).logits, batch["labels"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch["labels"])
        _, val_f1 = best_threshold(yva, predict_probs(model, val_loader))
        print(f"[{args.model_name}] Epoch {epoch}/{args.epochs} - loss: "
              f"{total_loss / len(train_ds):.4f} - val spam F1: {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, best_epoch, best_state = val_f1, epoch, copy.deepcopy(model.state_dict())
    train_sec = time.perf_counter() - t0
    model.load_state_dict(best_state)
    print(f"[{args.model_name}] chọn epoch {best_epoch} (val spam F1={best_f1:.4f})")

    val_probs = predict_probs(model, val_loader)
    t1 = time.perf_counter()
    test_probs = predict_probs(model, test_loader)
    infer_ms = (time.perf_counter() - t1) * 1000.0 / len(test_ds)

    name = f"Transformer_{args.model_name.replace('/', '_')}"
    save_probs(name, val_probs, test_probs)
    report_and_log(name, yva, val_probs, test_df["y"].to_numpy(), test_probs, train_sec, infer_ms)


if __name__ == "__main__":
    main()