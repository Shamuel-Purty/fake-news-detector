import os
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

EXPERIMENTS = [
    "english_stopwords",
    "no_stopwords"
]

# Reconstruct the exact dataframe used during feature extraction
df = pd.read_csv("data/processed/preprocessed_news.csv")

df["content"] = df["content"].fillna("").astype(str)
df = df.drop_duplicates(subset=["content"]).reset_index(drop=True)

print("========== DATASET VALIDATION ==========")
print("Unique records:", len(df))

for experiment in EXPERIMENTS:

    print(f"\n========== {experiment.upper()} ==========")

    data_dir = f"data/experiments/{experiment}"

    train_idx = np.load(
        os.path.join(data_dir, "train_indices.npy")
    )
    test_idx = np.load(
        os.path.join(data_dir, "test_indices.npy")
    )

    X_train = load_npz(os.path.join(data_dir, "X_train.npz"))
    X_test = load_npz(os.path.join(data_dir, "X_test.npz"))

    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    print("Train records:", len(train_idx))
    print("Test records:", len(test_idx))

    print("Train matrix:", X_train.shape)
    print("Test matrix:", X_test.shape)

    print("Train labels:", len(y_train))
    print("Test labels:", len(y_test))

    print("Index overlap:", len(set(train_idx) & set(test_idx)))

    print(
        "Index coverage:",
        len(set(train_idx) | set(test_idx)),
        "/",
        len(df)
    )

    print(
        "Train index mapping correct:",
        np.array_equal(df.iloc[train_idx]["label"].to_numpy(), y_train)
    )

    print(
        "Test index mapping correct:",
        np.array_equal(df.iloc[test_idx]["label"].to_numpy(), y_test)
    )

    print(
        "Train matrix alignment:",
        X_train.shape[0] == len(train_idx) == len(y_train)
    )

    print(
        "Test matrix alignment:",
        X_test.shape[0] == len(test_idx) == len(y_test)
    )