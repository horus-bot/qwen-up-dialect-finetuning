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
    text = re.sub(r"\s+", " ", text)  # remove extra spaces
    return text.strip()

def main():
    print("Loading parquet file...")
    df = pd.read_parquet(RAW_PATH)

    print("Columns in dataset:", df.columns.tolist())
    print("Total rows:", len(df))

    # 🔥 IMPORTANT:
    # Replace these column names if your dataset uses different names
    instruction_col = "instruction"
    input_col = "input"
    output_col = "output"

    if instruction_col not in df.columns:
        print("WARNING: Column names might be different. Check above output.")
        return

    df[instruction_col] = df[instruction_col].apply(clean_text)
    df[input_col] = df[input_col].apply(clean_text)
    df[output_col] = df[output_col].apply(clean_text)

    # Remove empty outputs
    df = df[df[output_col] != ""]

    print("Rows after cleaning:", len(df))

    # Convert to HuggingFace Dataset
    dataset = Dataset.from_pandas(df[[instruction_col, input_col, output_col]])

    # Save as JSON for training
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_json(PROCESSED_PATH)

    print(f"Processed dataset saved to {PROCESSED_PATH}")

if __name__ == "__main__":
    main()