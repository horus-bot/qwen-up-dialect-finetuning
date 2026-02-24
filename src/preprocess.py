import pandas as pd
import re
from pathlib import Path
from datasets import Dataset

RAW_PATH = Path("data/raw/upLanguage.parquet")
PROCESSED_PATH = Path("data/processed/train_dataset.json")

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def format_chat(example):
    user_message = f"{example['instruction']} {example['input']}".strip()
    assistant_message = example["response"]

    return (
        "<|im_start|>user\n"
        f"{user_message}\n"
        "<|im_end|>\n"
        "<|im_start|>assistant\n"
        f"{assistant_message}\n"
        "<|im_end|>"
    )

def main():
    print("Loading parquet file...")
    df = pd.read_parquet(RAW_PATH)

    print("Columns in dataset:", df.columns.tolist())
    print("Total rows:", len(df))

    df["instruction"] = df["instruction"].apply(clean_text)
    df["input"] = df["input"].apply(clean_text)
    df["response"] = df["response"].apply(clean_text)

    df = df[df["response"] != ""]

    print("Rows after cleaning:", len(df))

    dataset = Dataset.from_pandas(df[["instruction", "input", "response"]])

    dataset = dataset.map(lambda x: {"text": format_chat(x)})

    # Train / Validation Split
    dataset = dataset.train_test_split(test_size=0.1, seed=42)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset["train"].to_json("data/processed/train.json")
    dataset["test"].to_json("data/processed/val.json")

    print("Saved train and validation splits.")

if __name__ == "__main__":
    main()