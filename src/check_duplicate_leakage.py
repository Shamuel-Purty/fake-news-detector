import pandas as pd
import numpy as np

# Reconstruct the exact dataset used for feature extraction
df = pd.read_csv("data/processed/preprocessed_news.csv")

df["content"] = df["content"].fillna("").astype(str)
df = df.drop_duplicates(subset=["content"]).reset_index(drop=True)

# Use the saved split
data_dir = "data/experiments/no_stopwords"

train_idx = np.load(f"{data_dir}/train_indices.npy")
test_idx = np.load(f"{data_dir}/test_indices.npy")

train_df = df.iloc[train_idx].copy()
test_df = df.iloc[test_idx].copy()

# Exact content overlap
train_content = set(train_df["content"])
test_content = set(test_df["content"])

overlap = train_content.intersection(test_content)

print("========== DUPLICATE LEAKAGE CHECK ==========")

print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("Exact content overlap:", len(overlap))

# Duplicate text groups inside the complete dataset
duplicate_groups = (
    df.groupby("content")["label"]
    .nunique()
)

conflicting_groups = duplicate_groups[duplicate_groups > 1]

print(
    "Duplicate content groups with conflicting labels:",
    len(conflicting_groups)
)

# Display any overlapping examples
if overlap:
    print("\nOverlapping examples:")

    for content in list(overlap)[:5]:
        print("\nContent:", content[:300])

else:
    print("\nNo exact content overlap found.")

print("\n========== CHECK COMPLETED ==========")