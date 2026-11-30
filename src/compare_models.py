import numpy as np
import pandas as pd
import joblib
import os

from scipy.sparse import load_npz

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def compare_models():

    experiments = [
        "english_stopwords",
        "no_stopwords"
    ]

    models = {
        "Naive Bayes": "naive_bayes.pkl",
        "Logistic Regression": "logistic_regression.pkl",
        "Linear SVM": "linear_svm.pkl",
        "Random Forest": "random_forest.pkl"
    }

    results = []

    print("\n========== COMPLETE MODEL COMPARISON ==========")

    for experiment in experiments:

        print(f"\n========== {experiment.upper()} ==========")

        data_dir = f"data/experiments/{experiment}"
        model_dir = f"models/experiments/{experiment}"

        print("\nLoading test datasets...")

        X_test = load_npz(f"{data_dir}/X_test.npz")
        y_test = np.load(f"{data_dir}/y_test.npy")

        print("Testing records:", len(y_test))

        for model_name, filename in models.items():

            model_path = f"{model_dir}/{filename}"

            print(f"\nEvaluating {model_name}...")

            model = joblib.load(model_path)

            predictions = model.predict(X_test)

            accuracy = accuracy_score(y_test, predictions)

            precision = precision_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )

            recall = recall_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )

            f1 = f1_score(
                y_test,
                predictions,
                pos_label=1,
                zero_division=0
            )

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            tn, fp, fn, tp = matrix.ravel()

            print("\nAccuracy:", round(accuracy * 100, 2), "%")
            print("Precision:", round(precision * 100, 2), "%")
            print("Recall:", round(recall * 100, 2), "%")
            print("F1 Score:", round(f1 * 100, 2), "%")

            print("\nClassification Report:")
            print(classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                zero_division=0
            ))

            print("Confusion Matrix:")
            print(matrix) 

            results.append({
                "Model": model_name,
                "Experiment": experiment,
                "Accuracy": round(accuracy * 100, 2),
                "Precision": round(precision * 100, 2),
                "Recall": round(recall * 100, 2),
                "F1 Score": round(f1 * 100, 2),
                "True Negative": tn,
                "False Positive": fp,
                "False Negative": fn,
                "True Positive": tp
            })

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="F1 Score",
        ascending=False
    )

    os.makedirs("reports", exist_ok=True)

    comparison.to_csv(
        "reports/model_comparison.csv",
        index=False
    )

    print("\n========== FINAL MODEL RANKING ==========")

    print(comparison.to_string(index=False))

    print("\nComparison saved to:")
    print("reports/model_comparison.csv")

    print("\nALL MODEL COMPARISONS COMPLETED!")


if __name__ == "__main__":
    compare_models()