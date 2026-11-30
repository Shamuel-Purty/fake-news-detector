import pandas as pd
import numpy as np

cleaned = pd.read_csv("data/processed/cleaned_news.csv")
processed = pd.read_csv("data/processed/preprocessed_news.csv")

print("========== RECORD MAPPING VALIDATION ==========")

print("Cleaned records:", len(cleaned))
print("Preprocessed records:", len(processed))

print("\nChecking row counts...")
print("Row counts match:", len(cleaned) == len(processed))

print("\nChecking labels...")
labels_match = np.array_equal(
    cleaned["label"].to_numpy(),
    processed["label"].to_numpy()
)
print("Labels match row by row:", labels_match)

print("\nChecking normalized content...")

import re

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

expected_content = (
    cleaned["title"].fillna("").astype(str)
    + " "
    + cleaned["text"].fillna("").astype(str)
).apply(normalize_text)

content_match = np.array_equal(
    expected_content.to_numpy(),
    processed["content"].fillna("").to_numpy()
)

print("Content matches row by row:", content_match)

print("\n========== FINAL RESULT ==========")

if (
    len(cleaned) == len(processed)
    and labels_match
    and content_match
):
    print("SUCCESS: Reliable row mapping established.")
else:
    print("WARNING: Mapping mismatch detected.")