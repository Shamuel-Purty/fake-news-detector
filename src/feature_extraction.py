import pandas as pd
import numpy as np
import joblib
import os

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/processed/preprocessed_news.csv")

EXPERIMENT_PATH = Path("data/experiments")
MODEL_PATH = Path("models/experiments")
REPORT_PATH = Path("reports")

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 10000


# ==========================================
# ZERO VECTOR ANALYSIS
# ==========================================

def analyze_zero_vectors(X_train, X_test):

    train_zero = np.asarray(
        X_train.getnnz(axis=1) == 0
    ).ravel()

    test_zero = np.asarray(
        X_test.getnnz(axis=1) == 0
    ).ravel()

    train_count = int(train_zero.sum())
    test_count = int(test_zero.sum())

    print("\nZERO VECTOR REPORT")
    print("-" * 40)

    print(
        f"Training zero vectors: {train_count} "
        f"({train_count / len(train_zero) * 100:.2f}%)"
    )

    print(
        f"Testing zero vectors: {test_count} "
        f"({test_count / len(test_zero) * 100:.2f}%)"
    )

    return train_zero, test_zero


# ==========================================
# RUN ONE EXPERIMENT
# ==========================================

def run_experiment(
    name,
    stop_words,
    X_train,
    X_test,
    y_train,
    y_test,
    train_indices,
    test_indices,
    df
):

    print("\n" + "=" * 55)
    print(f"RUNNING EXPERIMENT: {name.upper()}")
    print("=" * 55)

    # Configure vectorizer
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        stop_words=stop_words
    )

    # Fit only on training data
    X_train_tfidf = vectorizer.fit_transform(X_train)

    # Transform testing data
    X_test_tfidf = vectorizer.transform(X_test)

    print("\nFeature extraction completed!")

    print("Training matrix:", X_train_tfidf.shape)
    print("Testing matrix:", X_test_tfidf.shape)
    print("Vocabulary size:", len(vectorizer.vocabulary_))

    # Analyze zero vectors
    train_zero, test_zero = analyze_zero_vectors(
        X_train_tfidf,
        X_test_tfidf
    )

    # Create separate output directories
    data_dir = EXPERIMENT_PATH / name
    model_dir = MODEL_PATH / name

    data_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Save vectorizer
    joblib.dump(
        vectorizer,
        model_dir / "tfidf_vectorizer.pkl"
    )

    # Save feature matrices
    save_npz(
        data_dir / "X_train.npz",
        X_train_tfidf
    )

    save_npz(
        data_dir / "X_test.npz",
        X_test_tfidf
    )

    # Save labels
    np.save(
        data_dir / "y_train.npy",
        y_train
    )

    np.save(
        data_dir / "y_test.npy",
        y_test
    )

    # Save split indices for investigation
    np.save(
        data_dir / "train_indices.npy",
        train_indices
    )

    np.save(
        data_dir / "test_indices.npy",
        test_indices
    )

    # Save zero-vector examples
    zero_records = []

    for mask, indices, split_name in [
        (train_zero, train_indices, "training"),
        (test_zero, test_indices, "testing")
    ]:

        for index in indices[mask]:

            record = df.loc[index]

            zero_records.append({
                "dataset_index": int(index),
                "split": split_name,
                "content": record["content"],
                "label": int(record["label"])
            })

    pd.DataFrame(zero_records).to_csv(
        data_dir / "zero_vector_records.csv",
        index=False
    )

    print("\nFiles saved successfully!")
    print("Data directory:", data_dir)
    print("Model directory:", model_dir)

    return {
        "Experiment": name,
        "Stopwords": str(stop_words),
        "Vocabulary Size": len(vectorizer.vocabulary_),
        "Training Records": X_train_tfidf.shape[0],
        "Testing Records": X_test_tfidf.shape[0],
        "Training Zero Vectors": int(train_zero.sum()),
        "Testing Zero Vectors": int(test_zero.sum()),
        "Training Zero %": round(
            train_zero.mean() * 100, 2
        ),
        "Testing Zero %": round(
            test_zero.mean() * 100, 2
        )
    }


# ==========================================
# MAIN FEATURE EXTRACTION
# ==========================================

def extract_features():

    print("\n" + "=" * 55)
    print("TF-IDF EXPERIMENT COMPARISON")
    print("=" * 55)

    # Load dataset
    print("\nLoading preprocessed dataset...")

    df = pd.read_csv(DATA_PATH)

    df["content"] = (
        df["content"].fillna("").astype(str)
    )

    df = df.drop_duplicates(
        subset=["content"],
        keep="first"
    ).reset_index(drop=True)

    print("Final dataset records:", len(df))

    X = df["content"]
    y = df["label"].astype(int)

    # Create one common split for both experiments
    print("\nCreating common train-test split...")

    train_indices, test_indices = train_test_split(
        df.index.to_numpy(),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices].to_numpy()
    y_test = y.iloc[test_indices].to_numpy()

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Experiment configurations
    experiments = [
        {
            "name": "english_stopwords",
            "stop_words": "english"
        },
        {
            "name": "no_stopwords",
            "stop_words": None
        }
    ]

    results = []

    # Run both experiments
    for experiment in experiments:

        result = run_experiment(
            name=experiment["name"],
            stop_words=experiment["stop_words"],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            train_indices=train_indices,
            test_indices=test_indices,
            df=df
        )

        results.append(result)

    # Create comparison report
    comparison = pd.DataFrame(results)

    REPORT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        REPORT_PATH / "tfidf_configuration_comparison.csv",
        index=False
    )

    # Display final comparison
    print("\n" + "=" * 65)
    print("FINAL TF-IDF COMPARISON")
    print("=" * 65)

    print(
        comparison.to_string(index=False)
    )

    print("\nComparison saved to:")
    print("reports/tfidf_configuration_comparison.csv")

    print("\nALL EXPERIMENTS COMPLETED!")


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":
    extract_features()