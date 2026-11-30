import os
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def check_near_duplicates():

    print("\n========== NEAR DUPLICATE INVESTIGATION ==========")

    # Load cleaned articles (verified row alignment)
    df = pd.read_csv("data/processed/cleaned_news.csv")

    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)

    # Preserve original article wording
    df["original_content"] = (
        df["title"] + " " + df["text"]
    ).str.lower().str.strip()

    # Load saved train/test indices
    data_dir = "data/experiments/no_stopwords"

    train_idx = np.load(
        f"{data_dir}/train_indices.npy"
    )

    test_idx = np.load(
        f"{data_dir}/test_indices.npy"
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    print("Training articles:", len(train_df))
    print("Testing articles:", len(test_df))

    print("\nVectorizing original articles...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2
    )

    X_train = vectorizer.fit_transform(
        train_df["original_content"]
    )

    X_test = vectorizer.transform(
        test_df["original_content"]
    )

    print("Training matrix:", X_train.shape)
    print("Testing matrix:", X_test.shape)

    print("\nFinding nearest training articles...")

    neighbors = NearestNeighbors(
        n_neighbors=1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    neighbors.fit(X_train)

    distances, indices = neighbors.kneighbors(X_test)

    similarities = 1 - distances.ravel()

    threshold = 0.90
    matches = []

    for i, similarity in enumerate(similarities):

        if similarity >= threshold:

            train_position = indices[i][0]

            matches.append({
                "Similarity": round(float(similarity), 4),
                "Test_Label": int(test_df.iloc[i]["label"]),
                "Train_Label": int(
                    train_df.iloc[train_position]["label"]
                ),
                "Test_Title": test_df.iloc[i]["title"],
                "Train_Title": train_df.iloc[train_position]["title"],
                "Test_Index": int(test_idx[i]),
                "Train_Index": int(train_idx[train_position])
            })

    results = pd.DataFrame(matches)

    if not results.empty:
        results = results.sort_values(
            by="Similarity",
            ascending=False
        )

    if not results.empty:
        same_labels = (
            results["Test_Label"] == results["Train_Label"]
        ).sum()

        different_labels = len(results) - same_labels

        print("\nLabel agreement:")
        print("Same labels:", same_labels)
        print("Different labels:", different_labels)

    os.makedirs("reports", exist_ok=True)

    results.to_csv(
        "reports/near_duplicate_investigation.csv",
        index=False
    )

    print("\n========== INVESTIGATION SUMMARY ==========")

    print("Similarity threshold:", threshold)
    print("Matching pairs:", len(results))

    if not results.empty:

        print("\nTop 10 matching pairs:")

        print(
            results.head(10).to_string(index=False)
        )

    else:
        print("\nNo pairs crossed the similarity threshold.")

    print("\nReport saved:")
    print("reports/near_duplicate_investigation.csv")

    print("\nINVESTIGATION COMPLETED!")


if __name__ == "__main__":
    check_near_duplicates()