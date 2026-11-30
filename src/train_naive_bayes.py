import numpy as np
import pandas as pd
import joblib
import os
import time

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


EXPERIMENTS = [
    "english_stopwords",
    "no_stopwords"
]


def train_naive_bayes():

    print("\n" + "=" * 55)
    print("NAIVE BAYES EXPERIMENT COMPARISON")
    print("=" * 55)

    results = []

    for experiment in EXPERIMENTS:

        print("\n" + "=" * 55)
        print("RUNNING:", experiment.upper())
        print("=" * 55)

        data_dir = os.path.join(
            "data", "experiments", experiment
        )

        model_dir = os.path.join(
            "models", "experiments", experiment
        )

        os.makedirs(model_dir, exist_ok=True)

        # Load experiment datasets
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

        # Train model
        print("\nTraining Multinomial Naive Bayes...")

        model = MultinomialNB()

        start_time = time.time()

        model.fit(X_train, y_train)

        training_time = time.time() - start_time

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation
        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        # Display results
        print("\n----- MODEL PERFORMANCE -----")

        print(f"Accuracy:  {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall:    {recall * 100:.2f}%")
        print(f"F1-score:  {f1 * 100:.2f}%")

        print(
            f"Training time: {training_time:.4f} seconds"
        )

        print("\nClassification Report:")
        print(
            classification_report(
                y_test,
                predictions,
                zero_division=0
            )
        )

        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, predictions))

        # Save model
        model_path = os.path.join(
            model_dir,
            "naive_bayes.pkl"
        )

        joblib.dump(model, model_path)

        print("\nModel saved:", model_path)

        # Store results
        results.append({
            "Model": "Multinomial Naive Bayes",
            "Experiment": experiment,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
            "Training Time": round(training_time, 4)
        })

    # Save comparison report
    print("\n" + "=" * 55)
    print("FINAL NAIVE BAYES COMPARISON")
    print("=" * 55)

    results_df = pd.DataFrame(results)

    print(results_df.to_string(index=False))

    os.makedirs("reports", exist_ok=True)

    results_df.to_csv(
        "reports/naive_bayes_comparison.csv",
        index=False
    )

    print(
        "\nComparison saved to:"
        " reports/naive_bayes_comparison.csv"
    )

    print("\nALL NAIVE BAYES EXPERIMENTS COMPLETED!")


if __name__ == "__main__":
    train_naive_bayes()