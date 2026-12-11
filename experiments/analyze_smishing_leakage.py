from pathlib import Path
import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ============================================================
# SmishSentinel - Smishing Near-Duplicate / Leakage Analysis
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "fishing_for_smishing"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Locate dataset
# ------------------------------------------------------------

csv_files = list(
    DATASET_DIR.rglob("final_dataset_output.csv")
)

if not csv_files:
    raise FileNotFoundError(
        "final_dataset_output.csv was not found."
    )

DATASET_PATH = csv_files[0]

print("=" * 70)
print("SmishSentinel - Near-Duplicate Leakage Analysis")
print("=" * 70)

print(f"Dataset: {DATASET_PATH}")
print()


# ------------------------------------------------------------
# Load
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

df["text"] = (
    df["text"]
    .astype(str)
    .str.strip()
)

print(f"Original rows: {len(df):,}")


# ------------------------------------------------------------
# Remove exact duplicate rows ONLY for analysis
# ------------------------------------------------------------

analysis_df = df.drop_duplicates().copy()

print(
    f"After exact duplicate-row removal: "
    f"{len(analysis_df):,}"
)

print()


# ------------------------------------------------------------
# Text normalization for template analysis
# ------------------------------------------------------------

def normalize_for_template(text: str) -> str:
    """
    Conservative normalization used ONLY to identify
    potentially similar message templates.

    This is NOT the SmishSentinel production normalizer.
    """

    text = text.lower()

    # Replace obvious variable components.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text,
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        "<EMAIL>",
        text,
    )

    text = re.sub(
        r"\b\d{5,}\b",
        "<NUMBER>",
        text,
    )

    # Collapse whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


analysis_df["template_text"] = (
    analysis_df["text"]
    .apply(normalize_for_template)
)


# ------------------------------------------------------------
# Exact template groups
# ------------------------------------------------------------

template_counts = (
    analysis_df["template_text"]
    .value_counts()
)

repeated_templates = template_counts[
    template_counts > 1
]

print(
    "Repeated normalized templates:",
    f"{len(repeated_templates):,}"
)

print(
    "Rows belonging to repeated templates:",
    f"{analysis_df['template_text'].isin(repeated_templates.index).sum():,}"
)

print()


# ------------------------------------------------------------
# Template leakage report
# ------------------------------------------------------------

template_report = (
    analysis_df
    .groupby("template_text")
    .agg(
        occurrences=("text", "size"),
        unique_texts=("text", "nunique"),
        scam_types=("scam_type", "nunique"),
        languages=("language", "nunique"),
    )
    .reset_index()
)

template_report = template_report[
    template_report["occurrences"] > 1
].sort_values(
    ["occurrences", "unique_texts"],
    ascending=[False, False],
)

template_report.to_csv(
    OUTPUT_DIR / "smishing_template_groups.csv",
    index=False,
)


# ------------------------------------------------------------
# Character n-gram TF-IDF
# ------------------------------------------------------------

print("Building character n-gram representation...")

unique_texts = (
    analysis_df["text"]
    .drop_duplicates()
    .reset_index(drop=True)
)

print(
    f"Unique texts for similarity analysis: "
    f"{len(unique_texts):,}"
)

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    sublinear_tf=True,
)

X = vectorizer.fit_transform(
    unique_texts
)

print(
    f"TF-IDF feature count: {X.shape[1]:,}"
)

print()


# ------------------------------------------------------------
# Nearest-neighbor similarity
# ------------------------------------------------------------

print("Searching for highly similar messages...")

# Cosine distance = 1 - cosine similarity.
nn = NearestNeighbors(
    n_neighbors=min(4, len(unique_texts)),
    metric="cosine",
    n_jobs=-1,
)

nn.fit(X)

distances, indices = nn.kneighbors(X)


# ------------------------------------------------------------
# Build similarity pairs
# ------------------------------------------------------------

pairs = []

seen_pairs = set()

for row_index in range(len(unique_texts)):

    source_text = unique_texts.iloc[row_index]

    for neighbor_position in range(1, indices.shape[1]):

        neighbor_index = indices[
            row_index,
            neighbor_position,
        ]

        if row_index == neighbor_index:
            continue

        similarity = 1.0 - distances[
            row_index,
            neighbor_position,
        ]

        pair = tuple(
            sorted(
                [row_index, neighbor_index]
            )
        )

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)

        pairs.append(
            {
                "text_a": unique_texts.iloc[
                    pair[0]
                ],
                "text_b": unique_texts.iloc[
                    pair[1]
                ],
                "similarity": float(similarity),
            }
        )


similarity_df = pd.DataFrame(pairs)


# ------------------------------------------------------------
# Similarity thresholds
# ------------------------------------------------------------

thresholds = [
    0.90,
    0.95,
    0.97,
    0.99,
]

threshold_results = {}

for threshold in thresholds:

    count = int(
        (
            similarity_df["similarity"]
            >= threshold
        ).sum()
    )

    threshold_results[
        f"{threshold:.2f}"
    ] = count

    print(
        f"Pairs with similarity >= "
        f"{threshold:.2f}: {count:,}"
    )

print()


# ------------------------------------------------------------
# Save high-similarity pairs
# ------------------------------------------------------------

high_similarity = similarity_df[
    similarity_df["similarity"] >= 0.90
].sort_values(
    "similarity",
    ascending=False,
)

high_similarity.to_csv(
    OUTPUT_DIR
    / "smishing_high_similarity_pairs.csv",
    index=False,
)


# ------------------------------------------------------------
# Dataset-level statistics
# ------------------------------------------------------------

dataset_stats = {
    "original_rows": int(len(df)),

    "after_exact_duplicate_row_removal":
        int(len(analysis_df)),

    "unique_texts":
        int(len(unique_texts)),

    "repeated_normalized_templates":
        int(len(repeated_templates)),

    "rows_in_repeated_templates":
        int(
            analysis_df[
                "template_text"
            ]
            .isin(
                repeated_templates.index
            )
            .sum()
        ),

    "tfidf_features":
        int(X.shape[1]),

    "similarity_pairs_analyzed":
        int(len(similarity_df)),

    "similarity_thresholds":
        threshold_results,
}


REPORT_PATH = (
    OUTPUT_DIR
    / "smishing_leakage_analysis.json"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        dataset_stats,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Display highest similarity examples
# ------------------------------------------------------------

print("=" * 70)
print("TOP HIGH-SIMILARITY MESSAGE PAIRS")
print("=" * 70)

if len(high_similarity) > 0:

    for _, row in high_similarity.head(10).iterrows():

        print(
            f"\nSimilarity: "
            f"{row['similarity']:.4f}"
        )

        print(
            "A:",
            row["text_a"][:300],
        )

        print(
            "B:",
            row["text_b"][:300],
        )

else:

    print(
        "No pairs above the 0.90 similarity threshold."
    )


print()
print("=" * 70)
print("LEAKAGE ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"Report: {REPORT_PATH}"
)

print(
    "Template report:",
    OUTPUT_DIR
    / "smishing_template_groups.csv",
)

print(
    "Similarity report:",
    OUTPUT_DIR
    / "smishing_high_similarity_pairs.csv",
)

print()
print(
    "Original dataset was NOT modified."
)