from pathlib import Path
import json
import pandas as pd


# ============================================================
# SmishSentinel - Fishing for Smishing Dataset Audit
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

csv_files = list(DATASET_DIR.rglob("final_dataset_output.csv"))

if not csv_files:
    raise FileNotFoundError(
        "Could not find final_dataset_output.csv inside "
        f"{DATASET_DIR}"
    )

if len(csv_files) > 1:
    print("Warning: multiple final_dataset_output.csv files found.")
    print("Using:", csv_files[0])

DATASET_PATH = csv_files[0]

print("=" * 70)
print("SmishSentinel - Smishing Dataset Audit")
print("=" * 70)
print(f"Dataset: {DATASET_PATH}")
print()


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print(f"Rows: {len(df):,}")
print(f"Columns: {len(df.columns)}")
print()


# ------------------------------------------------------------
# Basic validation
# ------------------------------------------------------------

required_columns = [
    "text",
    "language",
    "scam_type",
    "lure_principles",
]

missing_required = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_required:
    raise ValueError(
        f"Missing expected columns: {missing_required}"
    )


# ------------------------------------------------------------
# Missing values
# ------------------------------------------------------------

missing_values = df.isna().sum()

print("Missing values:")
print(missing_values.to_string())
print()


# ------------------------------------------------------------
# Exact duplicate rows
# ------------------------------------------------------------

duplicate_rows = int(df.duplicated().sum())

print(f"Exact duplicate rows: {duplicate_rows:,}")
print()


# ------------------------------------------------------------
# Duplicate messages
# ------------------------------------------------------------

duplicate_text_rows = int(
    df["text"].duplicated().sum()
)

text_counts = df["text"].value_counts()

repeated_texts = text_counts[
    text_counts > 1
]

print(
    f"Duplicate text rows: {duplicate_text_rows:,}"
)

print(
    f"Distinct repeated texts: {len(repeated_texts):,}"
)

print()


# ------------------------------------------------------------
# Text-level metadata conflicts
# ------------------------------------------------------------

text_group = df.groupby("text").agg(
    occurrences=("text", "size"),
    language_count=("language", "nunique"),
    scam_type_count=("scam_type", "nunique"),
)

multi_scam_type_texts = int(
    (text_group["scam_type_count"] > 1).sum()
)

multi_language_texts = int(
    (text_group["language_count"] > 1).sum()
)

print(
    "Repeated texts with multiple scam types:",
    f"{multi_scam_type_texts:,}",
)

print(
    "Repeated texts with multiple languages:",
    f"{multi_language_texts:,}",
)

print()


# ------------------------------------------------------------
# Language distribution
# ------------------------------------------------------------

language_distribution = (
    df["language"]
    .fillna("<MISSING>")
    .replace({
        "unknown": "<UNKNOWN>",
        "Unknown": "<UNKNOWN>",
    })
    .value_counts()
)

print("Top languages:")
print(
    language_distribution
    .head(20)
    .to_string()
)

print()


# ------------------------------------------------------------
# Scam type distribution
# ------------------------------------------------------------

scam_distribution = (
    df["scam_type"]
    .fillna("<MISSING>")
    .value_counts()
)

print("Scam types:")
print(
    scam_distribution.to_string()
)

print()


# ------------------------------------------------------------
# URL shortener analysis
# ------------------------------------------------------------

url_shortener_distribution = (
    df["url_shortener"]
    .fillna("<NONE>")
    .value_counts()
)

url_shortener_present = int(
    df["url_shortener"].notna().sum()
)

print(
    "Rows with URL-shortener metadata:",
    f"{url_shortener_present:,}",
)

print()

print("Top URL shorteners:")
print(
    url_shortener_distribution
    .head(20)
    .to_string()
)

print()


# ------------------------------------------------------------
# Sender metadata
# ------------------------------------------------------------

sender_id_present = int(
    df["sender_id"].notna().sum()
)

telephone_type_present = int(
    df["telephone_number_type"].notna().sum()
)

network_name_present = int(
    df["original_network_name"].notna().sum()
)

network_country_present = int(
    df["original_network_country"].notna().sum()
)

print("Sender/network metadata availability:")
print(
    f"sender_id: {sender_id_present:,}"
)

print(
    f"telephone_number_type: "
    f"{telephone_type_present:,}"
)

print(
    f"original_network_name: "
    f"{network_name_present:,}"
)

print(
    f"original_network_country: "
    f"{network_country_present:,}"
)

print()


# ------------------------------------------------------------
# Named entities
# ------------------------------------------------------------

named_entity_count = int(
    df["named_entity"].nunique(dropna=True)
)

print(
    "Distinct named entities:",
    f"{named_entity_count:,}"
)

print()


# ------------------------------------------------------------
# Lure principles
# ------------------------------------------------------------

lure_principle_count = int(
    df["lure_principles"].nunique(dropna=True)
)

print(
    "Distinct lure-principle values:",
    f"{lure_principle_count:,}"
)

print()


# ------------------------------------------------------------
# Text statistics
# ------------------------------------------------------------

text_lengths = (
    df["text"]
    .astype(str)
    .str.len()
)

text_statistics = {
    "minimum_characters": int(
        text_lengths.min()
    ),
    "maximum_characters": int(
        text_lengths.max()
    ),
    "mean_characters": float(
        text_lengths.mean()
    ),
    "median_characters": float(
        text_lengths.median()
    ),
}

print("Text length statistics:")

print(
    f"Minimum: "
    f"{text_statistics['minimum_characters']}"
)

print(
    f"Maximum: "
    f"{text_statistics['maximum_characters']}"
)

print(
    f"Mean: "
    f"{text_statistics['mean_characters']:.2f}"
)

print(
    f"Median: "
    f"{text_statistics['median_characters']:.2f}"
)

print()


# ------------------------------------------------------------
# Most repeated messages
# ------------------------------------------------------------

top_repeated = (
    text_counts
    .head(100)
    .rename_axis("text")
    .reset_index(name="occurrences")
)

top_repeated.to_csv(
    OUTPUT_DIR
    / "smishing_top_repeated_texts.csv",
    index=False,
)


# ------------------------------------------------------------
# Duplicate text metadata report
# ------------------------------------------------------------

duplicate_text_report = (
    text_group
    .loc[text_group["occurrences"] > 1]
    .sort_values(
        ["occurrences", "scam_type_count"],
        ascending=[False, False],
    )
    .reset_index()
)

duplicate_text_report.to_csv(
    OUTPUT_DIR
    / "smishing_duplicate_text_report.csv",
    index=False,
)


# ------------------------------------------------------------
# Audit report
# ------------------------------------------------------------

audit_report = {
    "dataset": str(DATASET_PATH),
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "column_names": df.columns.tolist(),

    "missing_values": {
        str(k): int(v)
        for k, v in missing_values.items()
    },

    "exact_duplicate_rows": duplicate_rows,

    "duplicate_text_rows": duplicate_text_rows,

    "distinct_repeated_texts":
        int(len(repeated_texts)),

    "repeated_texts_multiple_scam_types":
        multi_scam_type_texts,

    "repeated_texts_multiple_languages":
        multi_language_texts,

    "language_distribution": {
        str(k): int(v)
        for k, v in language_distribution.items()
    },

    "scam_type_distribution": {
        str(k): int(v)
        for k, v in scam_distribution.items()
    },

    "url_shortener_rows":
        url_shortener_present,

    "sender_id_rows":
        sender_id_present,

    "telephone_number_type_rows":
        telephone_type_present,

    "original_network_name_rows":
        network_name_present,

    "original_network_country_rows":
        network_country_present,

    "distinct_named_entities":
        named_entity_count,

    "distinct_lure_principles":
        lure_principle_count,

    "text_statistics":
        text_statistics,
}


REPORT_PATH = (
    OUTPUT_DIR
    / "smishing_dataset_audit.json"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        audit_report,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print("=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

print("Audit report:")
print(REPORT_PATH)

print()

print("Duplicate text report:")
print(
    OUTPUT_DIR
    / "smishing_duplicate_text_report.csv"
)

print()

print("Top repeated messages:")
print(
    OUTPUT_DIR
    / "smishing_top_repeated_texts.csv"
)

print()

print("Original dataset was NOT modified.")