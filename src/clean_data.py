import pandas as pd
import re
from pathlib import Path

RAW_PATH = Path("data/raw/WELFake_Dataset.csv")
PROCESSED_PATH = Path("data/processed/cleaned_news.csv")


def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_dataset():

    print("Loading dataset...")
    df = pd.read_csv(RAW_PATH)

    df = df.drop(columns=["Unnamed: 0"], errors="ignore")
    df = df.dropna(subset=["text"]).copy()

    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")

    print("Original records:", len(df))

    # Normalize combined article content
    df["content"] = (
        df["title"] + " " + df["text"]
    ).apply(normalize_text)

    # Remove empty articles
    df = df[df["content"] != ""].copy()

    # Identify conflicting labels before deduplication
    conflicts = (
        df.groupby("content")["label"].nunique() > 1
    )

    conflict_count = int(conflicts.sum())

    print("Conflicting article groups:", conflict_count)

    if conflict_count > 0:
        print("WARNING: Conflicting labels require investigation.")
        conflicting_content = conflicts[conflicts].index
        df = df[~df["content"].isin(conflicting_content)].copy()

    # Remove duplicate normalized articles
    before = len(df)

    df = df.drop_duplicates(
        subset=["content"],
        keep="first"
    ).copy()

    print("Duplicate articles removed:", before - len(df))

    # Retain original columns for downstream compatibility
    df = df.drop(columns=["content"])
    df = df.reset_index(drop=True)

    PROCESSED_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(PROCESSED_PATH, index=False)

    print("\nCLEANING COMPLETED")
    print("Final records:", len(df))
    print("Saved to:", PROCESSED_PATH)


if __name__ == "__main__":
    clean_dataset()