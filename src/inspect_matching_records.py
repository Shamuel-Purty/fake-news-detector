import pandas as pd
import joblib

from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from collections import defaultdict


def inspect_matching_records():

    print("\n===== MATCHING ARTICLE INVESTIGATION =====")

    # 1. Load original preprocessed dataset
    df = pd.read_csv(
        "data/processed/preprocessed_news.csv"
    )

    # 2. Reproduce the original train-test split
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    # 3. Load saved vectorizer and feature matrices
    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    X_train = load_npz(
        "data/processed/X_train.npz"
    )

    X_test = load_npz(
        "data/processed/X_test.npz"
    )

    print("\nTraining matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)

    # 4. Create training vector lookup
    train_lookup = defaultdict(list)

    for i in range(X_train.shape[0]):

        row = X_train.getrow(i)

        if row.nnz == 0:
            continue

        key = (
            tuple(row.indices),
            tuple(row.data)
        )

        train_lookup[key].append(train_idx[i])

    # 5. Investigate matching testing records
    print("\n===== MATCHING ARTICLES =====")

    matched_test_records = 0
    matched_pairs = 0

    for i in range(X_test.shape[0]):

        row = X_test.getrow(i)

        if row.nnz == 0:
            continue

        key = (
            tuple(row.indices),
            tuple(row.data)
        )

        if key not in train_lookup:
            continue

        matched_test_records += 1
        matched_pairs += len(train_lookup[key])

        test_original_idx = test_idx[i]
        test_record = df.loc[test_original_idx]

        print("\n--------------------------------")
        print("TEST ORIGINAL INDEX:", test_original_idx)
        print("TEST LABEL:", test_record["label"])

        # Display test article information
        for column in ["title", "text", "content"]:

            if column in df.columns:

                print(
                    f"TEST {column.upper()}:",
                    str(test_record[column])[:300]
                )

        # Display matching training articles
        for train_original_idx in train_lookup[key]:

            train_record = df.loc[train_original_idx]

            print("\nMATCHING TRAIN INDEX:",
                  train_original_idx)

            print("TRAIN LABEL:",
                  train_record["label"])

            for column in ["title", "text", "content"]:

                if column in df.columns:

                    print(
                        f"TRAIN {column.upper()}:",
                        str(train_record[column])[:300]
                    )

    # 6. Print investigation summary
    print("\n===== MATCHING SUMMARY =====")

    print(
        "Test records with exact matches:",
        matched_test_records
    )

    print(
        "Total matching train-test pairs:",
        matched_pairs
    )

    print("\n===== INVESTIGATION COMPLETED =====")


if __name__ == "__main__":
    inspect_matching_records()