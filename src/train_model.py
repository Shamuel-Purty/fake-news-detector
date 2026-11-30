import numpy as np
import joblib
import os

from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def train_model():

    print("Loading training and testing data...")

    X_train = load_npz("data/processed/X_train.npz")
    X_test = load_npz("data/processed/X_test.npz")

    y_train = np.load("data/processed/y_train.npy")
    y_test = np.load("data/processed/y_test.npy")

    print("Training Logistic Regression...")

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Training completed!")

    print("\nEvaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/logistic_regression.pkl")

    print("\nModel saved successfully!")
    print("Location: models/logistic_regression.pkl")


if __name__ == "__main__":
    train_model()