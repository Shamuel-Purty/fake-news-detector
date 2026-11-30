import os
import time
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def train_svm():

    print("\n========== LINEAR SVM EXPERIMENT ==========")

    experiments = {
        "english_stopwords": "data/experiments/english_stopwords",
        "no_stopwords": "data/experiments/no_stopwords"
    }

    results = []

    for experiment, data_dir in experiments.items():

        print(f"\n========== RUNNING: {experiment.upper()} ==========")

        print("\nLoading datasets...")

        X_train = load_npz(
            os.path.join(data_dir, "X_train.npz")
        )

        X_test = load_npz(
            os.path.join(data_dir, "X_test.npz")
        )

        y_train = np.load(
            os.path.join(data_dir, "y_train.npy")
        )

        y_test = np.load(
            os.path.join(data_dir, "y_test.npy")
        )

        print("Training records:", X_train.shape[0])
        print("Testing records:", X_test.shape[0])

        print("\nTraining Linear SVM...")

        model = LinearSVC(
            random_state=42,
            max_iter=3000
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

        # Save trained model
        model_dir = os.path.join(
            "models", "experiments", experiment
        )

        os.makedirs(model_dir, exist_ok=True)

        model_path = os.path.join(
            model_dir, "linear_svm.pkl"
        )

        joblib.dump(model, model_path)

        print("\nModel saved:", model_path)

        # Store experiment results
        results.append({
            "Model": "Linear SVM",
            "Experiment": experiment,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
            "Training Time": round(training_time, 4)
        })

    # Final comparison
    print("\n========== FINAL LINEAR SVM COMPARISON ==========")

    results_df = pd.DataFrame(results)

    print(results_df.to_string(index=False))

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        "reports/linear_svm_comparison.csv",
        index=False
    )

    print("\nComparison saved successfully!")

    print("\n========== SVM EXPERIMENTS COMPLETED ==========")


if __name__ == "__main__":
    train_svm()