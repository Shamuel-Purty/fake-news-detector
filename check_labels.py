import pandas as pd

df = pd.read_csv("data/processed/preprocessed_news.csv")

print("Label distribution:")
print(df["label"].value_counts())

print("\nSample fake news (Label 0):")
print(df[df["label"] == 0]["content"].head(3).to_string(index=False))

print("\nSample real news (Label 1):")
print(df[df["label"] == 1]["content"].head(3).to_string(index=False))