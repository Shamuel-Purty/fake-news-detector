import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.model_selection import train_test_split
from collections import defaultdict


def check_data_leakage():

    print("\n" + "=" * 50)
    print("          DATA LEAKAGE INVESTIGATION")
    print("=" * 50)

    # =========================================
    # 1. LOAD DATA
    # =========================================

    print("\n[1] Loading datasets...")

    df = pd.read_csv(
        "data/processed/preprocessed_news.csv"
    )

    X_train = load_npz(
        "data/processed/X_train.npz"
    )

    X_test = load_npz(
        "data/processed/X_test.npz"
    )

    y_train = np.load(
        "data/processed/y_train.npy"
    )

    y_test = np.load(
        "data/processed/y_test.npy"
    )

    print("Dataset records:", len(df))
    print("Training records:", X_train.shape[0])
    print("Testing records:", X_test.shape[0])

    # Validate dimensions
    if not (
        X_train.shape[0] == len(y_train)
        and X_test.shape[0] == len(y_test)
    ):
        raise ValueError("Feature and label sizes do not match!")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Training and testing feature sizes differ!")

    # =========================================
    # 2. CHECK ZERO VECTORS
    # =========================================

    print("\n[2] Checking zero TF-IDF vectors...")

    train_zero = int(
        (X_train.getnnz(axis=1) == 0).sum()
    )

    test_zero = int(
        (X_test.getnnz(axis=1) == 0).sum()
    )

    print("Zero vectors in training:", train_zero)
    print("Zero vectors in testing:", test_zero)

    # =========================================
    # 3. CHECK IDENTICAL NON-ZERO VECTORS
    # =========================================

    print("\n[3] Checking identical non-zero TF-IDF vectors...")

    train_lookup = defaultdict(list)

    # Store only non-zero training vectors
    for i in range(X_train.shape[0]):

        row = X_train.getrow(i)

        if row.nnz == 0:
            continue

        key = (
            tuple(row.indices),
            tuple(row.data)
        )

        train_lookup[key].append(int(y_train[i]))

    matching_test_records = 0
    matching_train_test_pairs = 0
    conflicting_label_records = 0

    for i in range(X_test.shape[0]):

        row = X_test.getrow(i)

        if row.nnz == 0:
            continue

        key = (
            tuple(row.indices),
            tuple(row.data)
        )

        if key in train_lookup:

            matching_test_records += 1

            labels = train_lookup[key]

            matching_train_test_pairs += len(labels)

            if any(
                label != int(y_test[i])
                for label in labels
            ):
                conflicting_label_records += 1

    print(
        "Non-zero matching test records:",
        matching_test_records
    )

    print(
        "Total matching train-test pairs:",
        matching_train_test_pairs
    )

    print(
        "Matching records with conflicting labels:",
        conflicting_label_records
    )

    # =========================================
    # 4. CHECK DUPLICATE CONTENT
    # =========================================

    print("\n[4] Checking duplicate article content...")

    if "content" not in df.columns:
        raise ValueError("Content column not found in dataset!")

    duplicates = df.duplicated(
        subset=["content"],
        keep=False
    )

    duplicate_records = int(duplicates.sum())

    duplicate_groups = int(
        df.loc[duplicates, "content"].nunique()
    )

    conflicts = (
        df.groupby("content")["label"]
        .nunique()
        .gt(1)
    )

    conflicting_groups = int(conflicts.sum())

    print("Records involved in duplicate content:",
          duplicate_records)

    print("Duplicate content groups:",
          duplicate_groups)

    print("Duplicate groups with conflicting labels:",
          conflicting_groups)

    # =========================================
    # 5. CHECK CROSS-SPLIT CONTENT OVERLAP
    # =========================================

    print("\n[5] Checking cross-split duplicate content...")

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.2,
        random_state=42,
        stratify=df["label"]
    )

    train_content = set(
        df.iloc[train_idx]["content"].dropna()
    )

    test_content = set(
        df.iloc[test_idx]["content"].dropna()
    )

    overlap = train_content.intersection(test_content)

    print("Unique training articles:", len(train_content))
    print("Unique testing articles:", len(test_content))
    print("Exact content overlap:", len(overlap))

    if overlap:

        print("\nExamples of overlapping articles:")

        for item in list(overlap)[:5]:
            print("-", item[:200])

    # =========================================
    # 6. FINAL INVESTIGATION REPORT
    # =========================================

    print("\n" + "=" * 50)
    print("             FINAL LEAKAGE REPORT")
    print("=" * 50)

    print("\nZERO VECTORS")
    print("Training:", train_zero)
    print("Testing:", test_zero)

    print("\nIDENTICAL NON-ZERO TF-IDF VECTORS")
    print("Matching test records:", matching_test_records)
    print("Matching train-test pairs:", matching_train_test_pairs)
    print("Conflicting labels:", conflicting_label_records)

    print("\nDUPLICATE CONTENT")
    print("Duplicate records:", duplicate_records)
    print("Duplicate groups:", duplicate_groups)
    print("Conflicting label groups:", conflicting_groups)

    print("\nCROSS-SPLIT CONTENT")
    print("Exact content overlap:", len(overlap))

    print("\n" + "=" * 50)
    print("           INVESTIGATION SUMMARY")
    print("=" * 50)

    if len(overlap) > 0:
        print("WARNING: Exact content overlap detected.")

    else:
        print("PASS: No exact content overlap detected.")

    if conflicting_groups > 0:
        print("WARNING: Duplicate articles have conflicting labels.")

    else:
        print("PASS: No conflicting duplicate labels detected.")

    if conflicting_label_records > 0:
        print("WARNING: Matching TF-IDF vectors have conflicting labels.")

    else:
        print("PASS: No conflicting labels among exact vector matches.")

    if matching_test_records > 0:
        print(
            "NOTE: Non-zero identical TF-IDF vectors exist."
        )
        print(
            "These require content-level investigation."
        )

    else:
        print("PASS: No identical non-zero TF-IDF vectors detected.")

    if train_zero > 0 or test_zero > 0:
        print(
            "NOTE: Zero vectors exist and should be investigated separately."
        )

    print("\nInvestigation completed!")


if __name__ == "__main__":
    check_data_leakage()