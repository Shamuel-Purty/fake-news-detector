import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/processed/preprocessed_news.csv")
TRAIN_PATH = Path("data/processed/X_train.npz")
TEST_PATH = Path("data/processed/X_test.npz")

REPORT_PATH = Path("reports/low_information_articles.csv")


def inspect_dataset():

    print("\n" + "=" * 50)
    print("       LOW-INFORMATION DATA INVESTIGATION")
    print("=" * 50)

    # 1. Load dataset
    print("\n[1] Loading dataset...")

    df = pd.read_csv(DATA_PATH)

    df["content"] = df["content"].fillna("").astype(str)

    print("Total records:", len(df))

    # 2. Calculate text statistics
    print("\n[2] Calculating text statistics...")

    df["character_count"] = df["content"].str.len()

    df["tokens"] = df["content"].apply(
        lambda x: x.split()
    )

    df["word_count"] = df["tokens"].apply(len)

    df["unique_word_count"] = df["tokens"].apply(
        lambda x: len(set(x))
    )

    df["unique_word_ratio"] = np.where(
        df["word_count"] > 0,
        df["unique_word_count"] / df["word_count"],
        0
    )

    # 3. Identify potentially low-information articles
    print("\n[3] Identifying low-information articles...")

    df["very_short"] = df["word_count"] <= 5

    df["short_content"] = df["character_count"] <= 30

    df["low_word_diversity"] = (
        (df["word_count"] >= 2) &
        (df["unique_word_count"] <= 2)
    )

    df["potentially_low_information"] = (
        df["very_short"] |
        df["short_content"] |
        df["low_word_diversity"]
    )

    print(
        "Very short articles:",
        df["very_short"].sum()
    )

    print(
        "Articles with short content:",
        df["short_content"].sum()
    )

    print(
        "Articles with low word diversity:",
        df["low_word_diversity"].sum()
    )

    print(
        "Potentially low-information articles:",
        df["potentially_low_information"].sum()
    )

    # 4. Inspect zero TF-IDF vectors
    print("\n[4] Checking zero TF-IDF vectors...")

    X_train = load_npz(TRAIN_PATH)
    X_test = load_npz(TEST_PATH)

    train_idx, test_idx = train_test_split(
        df.index.to_numpy(),
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    train_zero = np.asarray(
        X_train.getnnz(axis=1) == 0
    ).ravel()

    test_zero = np.asarray(
        X_test.getnnz(axis=1) == 0
    ).ravel()

    train_zero_indices = train_idx[train_zero]
    test_zero_indices = test_idx[test_zero]

    print("Zero vectors in training:", train_zero.sum())
    print("Zero vectors in testing:", test_zero.sum())

    # 5. Show zero-vector article samples
    print("\n[5] Zero-vector article examples:")

    for index in list(train_zero_indices[:5]):
        print("\nTRAIN INDEX:", index)
        print("CONTENT:", df.loc[index, "content"][:200])

    for index in list(test_zero_indices[:5]):
        print("\nTEST INDEX:", index)
        print("CONTENT:", df.loc[index, "content"][:200])

    # 6. Generate investigation report
    print("\n[6] Saving investigation report...")

    flagged = df[df["potentially_low_information"]].copy()

    flagged["dataset_index"] = flagged.index

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    flagged.to_csv(REPORT_PATH, index=False)

    # 7. Final summary
    print("\n" + "=" * 50)
    print("           INVESTIGATION SUMMARY")
    print("=" * 50)

    print("Total dataset records:", len(df))

    print(
        "Potentially low-information records:",
        len(flagged)
    )

    print("Zero training vectors:", train_zero.sum())
    print("Zero testing vectors:", test_zero.sum())

    print("\nReport saved to:", REPORT_PATH)

    print("\nInvestigation completed!")


if __name__ == "__main__":
    inspect_dataset()