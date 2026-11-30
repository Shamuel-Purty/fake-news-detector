import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def perform_eda():

    print("Loading cleaned dataset...")

    file_path = Path("data/processed/cleaned_news.csv")
    df = pd.read_csv(file_path)

    # 1. Basic information
    print("\n========== DATASET OVERVIEW ==========")
    print("Dataset Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    # 2. Label distribution
    print("\n========== LABEL DISTRIBUTION ==========")
    print(df["label"].value_counts())

    # 3. Text length analysis
    df["text_length"] = df["text"].astype(str).apply(len)

    # Outlier investigation
    print("\n========== OUTLIER ANALYSIS ==========")

    print("\nLength Percentiles:")
    print(df["text_length"].quantile(
        [0.90, 0.95, 0.99, 0.995, 1.0]
    ))

    print("\n5 Longest Articles:")

    longest_articles = df.nlargest(
        5, "text_length"
    )

    for index, row in longest_articles.iterrows():
        print("\n--------------------------------")
        print("Title:", row["title"])
        print("Length:", row["text_length"])
        print("Label:", row["label"])

        print("\nArticle Preview:")
        print(str(row["text"])[:500])
        print("--------------------------------")

    # Visualize distribution without extreme values
    limit = df["text_length"].quantile(0.99)

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["text_length"].clip(upper=limit),
        bins=50
    )

    plt.title("Article Length Distribution (99th Percentile View)")
    plt.xlabel("Article Length (Characters)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("reports/article_length_zoomed.png")
    plt.show()

    print("\n========== TEXT STATISTICS ==========")
    print(df["text_length"].describe())

    # 4. Plot label distribution
    df["label"].value_counts().sort_index().plot(
        kind="bar",
        title="Fake vs Real News Distribution"
    )

    plt.xlabel("Label")
    plt.ylabel("Number of Articles")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("reports/label_distribution.png")
    plt.show()

    # 5. Plot article length distribution
    plt.figure(figsize=(10, 5))

    plt.hist(df["text_length"], bins=50)

    plt.title("News Article Length Distribution")
    plt.xlabel("Article Length (Characters)")
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.savefig("reports/article_length.png")
    plt.show()

    print("\nEDA COMPLETED!")


if __name__ == "__main__":
    perform_eda()
