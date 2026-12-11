from pathlib import Path
import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


# ============================================================
# SmishSentinel - Cross-Dataset Overlap Analysis
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


SMISHING_PATH = (
    PROCESSED_DIR
    / "smishing_canonical.csv"
)

LEGITIMATE_PATH = (
    PROCESSED_DIR
    / "legitimate_canonical.csv"
)


# ------------------------------------------------------------
# Load datasets
# ------------------------------------------------------------

if not SMISHING_PATH.exists():
    raise FileNotFoundError(
        f"Missing:\n{SMISHING_PATH}"
    )

if not LEGITIMATE_PATH.exists():
    raise FileNotFoundError(
        f"Missing:\n{LEGITIMATE_PATH}"
    )


smishing = pd.read_csv(
    SMISHING_PATH
)

legitimate = pd.read_csv(
    LEGITIMATE_PATH
)


print("=" * 70)
print("SmishSentinel - Cross-Dataset Overlap Analysis")
print("=" * 70)

print(
    f"Smishing messages: "
    f"{len(smishing):,}"
)

print(
    f"Legitimate messages: "
    f"{len(legitimate):,}"
)

print()


# ------------------------------------------------------------
# Exact overlap
# ------------------------------------------------------------

smishing_messages = set(
    smishing["message"]
    .astype(str)
)

legitimate_messages = set(
    legitimate["message"]
    .astype(str)
)

exact_overlap = (
    smishing_messages
    & legitimate_messages
)


print(
    "Exact message overlap:",
    f"{len(exact_overlap):,}"
)

print()


# ------------------------------------------------------------
# Conservative normalization
# ------------------------------------------------------------

def normalize_text(text: str) -> str:

    text = text.lower()

    # Normalize URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text,
    )

    # Normalize email addresses.
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        "<EMAIL>",
        text,
    )

    # Normalize long numbers.
    text = re.sub(
        r"\b\d{4,}\b",
        "<NUMBER>",
        text,
    )

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


smishing_normalized = (
    smishing["message"]
    .astype(str)
    .apply(normalize_text)
)

legitimate_normalized = (
    legitimate["message"]
    .astype(str)
    .apply(normalize_text)
)


smishing_normalized_set = set(
    smishing_normalized
)

legitimate_normalized_set = set(
    legitimate_normalized
)

normalized_overlap = (
    smishing_normalized_set
    & legitimate_normalized_set
)


print(
    "Normalized-text overlap:",
    f"{len(normalized_overlap):,}"
)

print()


# ------------------------------------------------------------
# Character n-gram similarity
# ------------------------------------------------------------

print(
    "Building character n-gram representation..."
)

all_messages = pd.concat(
    [
        smishing["message"],
        legitimate["message"],
    ],
    ignore_index=True,
)


vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=100000,
    sublinear_tf=True,
)

X = vectorizer.fit_transform(
    all_messages
)


smishing_count = len(smishing)

X_smishing = X[
    :smishing_count
]

X_legitimate = X[
    smishing_count:
]


print(
    f"TF-IDF features: "
    f"{X.shape[1]:,}"
)

print()


# ------------------------------------------------------------
# Find nearest legitimate message for each smishing message
# ------------------------------------------------------------

print(
    "Searching for cross-dataset near-duplicates..."
)

nn = NearestNeighbors(
    n_neighbors=1,
    metric="cosine",
    n_jobs=-1,
)

nn.fit(X_legitimate)

distances, indices = nn.kneighbors(
    X_smishing
)


nearest_similarity = (
    1.0 - distances[:, 0]
)


# ------------------------------------------------------------
# Threshold analysis
# ------------------------------------------------------------

thresholds = [
    0.80,
    0.85,
    0.90,
    0.95,
    0.97,
    0.99,
]

threshold_results = {}

for threshold in thresholds:

    count = int(
        (
            nearest_similarity
            >= threshold
        ).sum()
    )

    threshold_results[
        f"{threshold:.2f}"
    ] = count

    print(
        f"Smishing messages with a "
        f"legitimate nearest-neighbor "
        f"similarity >= {threshold:.2f}: "
        f"{count:,}"
    )

print()


# ------------------------------------------------------------
# Save high-similarity cross-dataset pairs
# ------------------------------------------------------------

rows = []

for i, similarity in enumerate(
    nearest_similarity
):

    if similarity < 0.90:
        continue

    legitimate_index = (
        indices[i, 0]
    )

    rows.append(
        {
            "smishing_message":
                smishing.iloc[i]["message"],

            "legitimate_message":
                legitimate.iloc[
                    legitimate_index
                ]["message"],

            "similarity":
                float(similarity),
        }
    )


similarity_df = pd.DataFrame(rows)

if not similarity_df.empty:

    similarity_df = (
        similarity_df
        .sort_values(
            "similarity",
            ascending=False,
        )
    )

similarity_path = (
    OUTPUT_DIR
    / "cross_dataset_high_similarity.csv"
)

similarity_df.to_csv(
    similarity_path,
    index=False,
)


# ------------------------------------------------------------
# Save exact / normalized overlaps
# ------------------------------------------------------------

overlap_path = (
    OUTPUT_DIR
    / "cross_dataset_exact_overlap.txt"
)

with open(
    overlap_path,
    "w",
    encoding="utf-8",
) as f:

    for message in sorted(
        exact_overlap
    ):

        f.write(
            message
            + "\n"
        )


normalized_overlap_path = (
    OUTPUT_DIR
    / "cross_dataset_normalized_overlap.txt"
)

with open(
    normalized_overlap_path,
    "w",
    encoding="utf-8",
) as f:

    for message in sorted(
        normalized_overlap
    ):

        f.write(
            message
            + "\n"
        )


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

report = {
    "smishing_messages":
        int(len(smishing)),

    "legitimate_messages":
        int(len(legitimate)),

    "exact_overlap":
        int(len(exact_overlap)),

    "normalized_overlap":
        int(len(normalized_overlap)),

    "near_duplicate_thresholds":
        threshold_results,

    "tfidf_features":
        int(X.shape[1]),

    "high_similarity_pairs":
        int(len(similarity_df)),
}


report_path = (
    OUTPUT_DIR
    / "cross_dataset_overlap.json"
)

with open(
    report_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Display top examples
# ------------------------------------------------------------

print("=" * 70)
print("TOP CROSS-DATASET SIMILARITY EXAMPLES")
print("=" * 70)

if similarity_df.empty:

    print(
        "No cross-dataset pairs reached "
        "the 0.90 threshold."
    )

else:

    for _, row in (
        similarity_df
        .head(10)
        .iterrows()
    ):

        print()
        print(
            f"Similarity: "
            f"{row['similarity']:.4f}"
        )

        print(
            "SMISHING:"
        )

        print(
            row["smishing_message"][:300]
        )

        print(
            "LEGITIMATE:"
        )

        print(
            row["legitimate_message"][:300]
        )


print()
print("=" * 70)
print("CROSS-DATASET ANALYSIS COMPLETE")
print("=" * 70)

print(
    f"Report: {report_path}"
)

print(
    f"Similarity report: "
    f"{similarity_path}"
)

print(
    f"Exact overlap: "
    f"{overlap_path}"
)

print(
    f"Normalized overlap: "
    f"{normalized_overlap_path}"
)

print()
print(
    "Neither source dataset was modified."
)