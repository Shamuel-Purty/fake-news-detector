import pandas as pd
import re

def preprocess_text(text):
    # Convert text to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)

    # Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset():
    print("Loading cleaned dataset...")

    df = pd.read_csv("data/processed/cleaned_news.csv")

    # Combine title and article text
    df["content"] = (
        df["title"].fillna("") + " " +
        df["text"].fillna("")
    )

    print("Preprocessing text...")

    df["content"] = df["content"].apply(preprocess_text)

    # Remove empty articles
    df = df[df["content"].str.strip() != ""]

    # Save processed dataset
    df[["content", "label"]].to_csv(
        "data/processed/preprocessed_news.csv",
        index=False
    )

    print("\nPreprocessing completed!")
    print("Final dataset shape:", df.shape)
    print("Saved to: data/processed/preprocessed_news.csv")


if __name__ == "__main__":
    preprocess_dataset()