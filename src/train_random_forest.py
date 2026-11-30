import numpy as np
import pandas as pd
import joblib
import os
import time

from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def train_random_forest():

    experiments = ["english_stopwords", "no_stopwords"]
    results = []

    print("\n========== RANDOM FOREST EXPERIMENT ==========")

    for experiment in experiments:

        print(f"\n========== RUNNING: {experiment.upper()} ==========")

        data_dir = f"data/experiments/{experiment}"
        model_dir = f"models/experiments/{experiment}"

        os.makedirs(model_dir, exist_ok=True)

        print("\nLoading datasets...")

        X_train = load_npz(f"{data_dir}/X_train.npz")
        X_test = load_npz(f"{data_dir}/X_test.npz")

        y_train = np.load(f"{data_dir}/y_train.npy")
        y_test = np.load(f"{data_dir}/y_test.npy")

        print("Training records:", len(y_train))
        print("Testing records:", len(y_test))

        print("\nTraining Random Forest...")

        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=100,
            max_features="sqrt",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        start_time = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, pos_label=1, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, pos_label=1, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, pos_label=1, zero_division=0
        )

        print("\n========== MODEL PERFORMANCE ==========")

        print(f"Accuracy: {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall: {recall * 100:.2f}%")
        print(f"F1-score: {f1 * 100:.2f}%")
        print(f"Training time: {training_time:.4f} seconds")

        print("\nClassification Report:")
        print(classification_report(y_test, predictions))

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        model_path = f"{model_dir}/random_forest.pkl"

        joblib.dump(model, model_path)

        print("\nModel saved:", model_path)

        results.append({
            "Model": "Random Forest",
            "Experiment": experiment,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
            "Training Time": round(training_time, 4)
        })

    comparison = pd.DataFrame(results)

    os.makedirs("reports", exist_ok=True)

    comparison.to_csv(
        "reports/random_forest_comparison.csv",
        index=False
    )

    print("\n========== FINAL RANDOM FOREST COMPARISON ==========")
    print(comparison.to_string(index=False))

    print("\nComparison saved successfully!")
    print("\nRANDOM FOREST EXPERIMENTS COMPLETED!")


if __name__ == "__main__":
    train_random_forest()