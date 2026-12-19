import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/SMSSpamCollection")
TRAIN_PATH = Path("data/train.csv")
VAL_PATH = Path("data/val.csv")
TEST_PATH = Path("data/test.csv")


def clean_basic(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " <url> ", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " <email> ", text)
    text = re.sub(r"\b\d{5,}\b", " <num> ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_ml(text: str) -> str:
    text = clean_basic(text)
    text = re.sub(r"[^a-z0-9<>\s£$€!?.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    if not RAW_PATH.exists():
        raise SystemExit(
            f"Không thấy {RAW_PATH}. Tải UCI SMS Spam Collection và đặt file "
            "'SMSSpamCollection' vào thư mục data/."
        )
    df = pd.read_csv(RAW_PATH, sep="\t", header=None, names=["label", "text"], quoting=3)
    n_raw = len(df)
    df = df.dropna(subset=["label", "text"]).drop_duplicates(subset=["label", "text"])
    df = df.drop_duplicates(subset=["text"], keep=False).reset_index(drop=True)
    print(f"Loaded {n_raw} rows -> {len(df)} rows after removing duplicates.")

    df["y"] = (df["label"].str.strip().str.lower() == "spam").astype(int)
    df["text_raw"] = df["text"].astype(str).str.strip()
    df["text_ml"] = df["text_raw"].apply(clean_ml)
    df["text_nn"] = df["text_raw"].apply(clean_basic)

    cols = ["y", "text_raw", "text_ml", "text_nn"]
    train_val_df, test_df = train_test_split(
        df[cols], test_size=0.15, stratify=df["y"], random_state=42
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=0.1765, stratify=train_val_df["y"], random_state=42
    )  # ~70% train / 15% val / 15% test

    train_df.to_csv(TRAIN_PATH, index=False)
    val_df.to_csv(VAL_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print(f"Saved {len(train_df)} train, {len(val_df)} val, {len(test_df)} test rows.")
    print(
        "Spam ratio ->",
        f"train={train_df['y'].mean():.4f},",
        f"val={val_df['y'].mean():.4f},",
        f"test={test_df['y'].mean():.4f}",
    )


if __name__ == "__main__":
    main()