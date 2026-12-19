import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RESULTS_DIR = Path("results")


class HFSpamDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_len,
        )
        self.labels = list(labels)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_tokenizer(model_name: str):
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def predict_probs(model, loader, device: torch.device) -> np.ndarray:
    model.eval()
    probs_list = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            probs_list.extend(probs.cpu().numpy().tolist())
    return np.array(probs_list, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="prajjwal1/bert-tiny")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    train_df = pd.read_csv("data/train.csv").fillna({"text_nn": ""})
    val_df = pd.read_csv("data/val.csv").fillna({"text_nn": ""})
    test_df = pd.read_csv("data/test.csv").fillna({"text_nn": ""})

    tokenizer = load_tokenizer(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).to(device)

    train_ds = HFSpamDataset(train_df["text_nn"], train_df["y"], tokenizer, args.max_len)
    val_ds = HFSpamDataset(val_df["text_nn"], val_df["y"], tokenizer, args.max_len)
    test_ds = HFSpamDataset(test_df["text_nn"], test_df["y"], tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch["labels"])
        print(f"[{args.model_name}] Epoch {epoch}/{args.epochs} - loss: {total_loss / len(train_ds):.4f}")
    train_sec = time.perf_counter() - t0

    val_probs = predict_probs(model, val_loader, device)

    model.eval()
    test_probs_list = []
    t1 = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            test_probs_list.extend(probs.cpu().numpy().tolist())
    infer_ms = (time.perf_counter() - t1) * 1000.0 / len(test_ds)

    test_probs = np.array(test_probs_list, dtype=np.float32)
    y_test = test_df["y"].to_numpy()
    preds = (test_probs >= 0.5).astype(int)

    safe_name = f"Transformer_{args.model_name.replace('/', '_')}"
    np.save(RESULTS_DIR / f"{safe_name}_val_probs.npy", val_probs)
    np.save(RESULTS_DIR / f"{safe_name}_test_probs.npy", test_probs)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, pos_label=1, average="binary", zero_division=0
    )
    entry = {
        "model": f"Transformer_{args.model_name}",
        "spam_precision": round(float(precision), 4),
        "spam_recall": round(float(recall), 4),
        "spam_f1": round(float(f1), 4),
        "train_time_sec": round(float(train_sec), 4),
        "infer_ms_per_msg": round(float(infer_ms), 4),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }
    with (RESULTS_DIR / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"\n=== Transformer_{args.model_name} ===")
    print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=4))
    print(f"Train: {train_sec:.3f}s | Latency: {infer_ms:.4f} ms/msg")


if __name__ == "__main__":
    main()