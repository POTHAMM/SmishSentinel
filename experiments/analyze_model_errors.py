from pathlib import Path
import pandas as pd
import re
import json


# ============================================================
# SmishSentinel - Model Error Analysis
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


ROBERTA_PATH = (
    METRICS_DIR /
    "final_roberta_validation_predictions.csv"
)

DISTILBERT_PATH = (
    METRICS_DIR /
    "final_distilbert_validation_predictions.csv"
)


OUTPUT_CSV = (
    METRICS_DIR /
    "model_error_analysis.csv"
)

SUMMARY_JSON = (
    METRICS_DIR /
    "model_error_analysis_summary.json"
)


# ------------------------------------------------------------
# Load predictions
# ------------------------------------------------------------

roberta = pd.read_csv(
    ROBERTA_PATH
)

distilbert = pd.read_csv(
    DISTILBERT_PATH
)


# ------------------------------------------------------------
# Basic validation
# ------------------------------------------------------------

assert len(roberta) == len(distilbert)

assert (
    roberta["record_id"].values
    == distilbert["record_id"].values
).all()

assert (
    roberta["true_label"].values
    == distilbert["true_label"].values
).all()


# ------------------------------------------------------------
# Build combined error table
# ------------------------------------------------------------

df = pd.DataFrame({
    "record_id":
        roberta["record_id"],

    "message":
        roberta["message"],

    "true_label":
        roberta["true_label"],

    "roberta_prediction":
        roberta["predicted_label"],

    "distilbert_prediction":
        distilbert["predicted_label"],
})


df["roberta_error"] = (
    df["true_label"]
    != df["roberta_prediction"]
)

df["distilbert_error"] = (
    df["true_label"]
    != df["distilbert_prediction"]
)


# ------------------------------------------------------------
# Error type
# ------------------------------------------------------------

def get_error_type(row):

    true_label = row["true_label"]
    roberta_pred = row["roberta_prediction"]
    distilbert_pred = row["distilbert_prediction"]

    roberta_error = row["roberta_error"]
    distilbert_error = row["distilbert_error"]

    if not roberta_error and not distilbert_error:
        return "Correct - Both"

    if roberta_error and distilbert_error:

        if true_label == 1:
            return "Both False Negative"

        return "Both False Positive"

    if roberta_error:

        if true_label == 1:
            return "RoBERTa False Negative"

        return "RoBERTa False Positive"

    if distilbert_error:

        if true_label == 1:
            return "DistilBERT False Negative"

        return "DistilBERT False Positive"

    return "Other"


df["error_type"] = df.apply(
    get_error_type,
    axis=1,
)


# ------------------------------------------------------------
# Text feature extraction
# ------------------------------------------------------------

URL_PATTERN = re.compile(
    r"(https?://|www\.|"
    r"hxxps?://|"
    r"\[.\]|\(\.\)|"
    r"\b[a-zA-Z0-9-]+\.[a-zA-Z]{2,}\b)",
    re.IGNORECASE,
)


PHONE_PATTERN = re.compile(
    r"(?<!\d)"
    r"(?:\+?\d[\d\s().-]{7,}\d)"
    r"(?!\d)"
)


EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


URGENT_WORDS = [
    "urgent",
    "immediately",
    "now",
    "asap",
    "quickly",
    "final warning",
    "act now",
    "within",
    "expires",
    "deadline",
]


ACCOUNT_WORDS = [
    "account",
    "bank",
    "login",
    "password",
    "verify",
    "verification",
    "security",
    "suspended",
    "locked",
    "blocked",
]


PAYMENT_WORDS = [
    "payment",
    "pay",
    "refund",
    "invoice",
    "money",
    "cash",
    "fee",
    "charge",
    "transaction",
]


DELIVERY_WORDS = [
    "delivery",
    "package",
    "parcel",
    "shipment",
    "courier",
    "tracking",
]


REWARD_WORDS = [
    "winner",
    "won",
    "prize",
    "reward",
    "gift",
    "claim",
    "congratulations",
]


def contains_any(text, words):

    text_lower = text.lower()

    return any(
        word in text_lower
        for word in words
    )


def count_urls(text):

    return len(
        URL_PATTERN.findall(text)
    )


def has_phone(text):

    return bool(
        PHONE_PATTERN.search(text)
    )


def has_email(text):

    return bool(
        EMAIL_PATTERN.search(text)
    )


def detect_obfuscation(text):

    indicators = [
        "hxxp",
        "[.]",
        "(.)",
        "0",
        "1",
        "3",
        "5",
        "7",
        "zero width",
    ]

    text_lower = text.lower()

    return any(
        indicator in text_lower
        for indicator in indicators
    )


df["message_length"] = (
    df["message"]
    .astype(str)
    .str.len()
)

df["url_count"] = (
    df["message"]
    .astype(str)
    .apply(count_urls)
)

df["has_url"] = (
    df["url_count"] > 0
)

df["has_phone"] = (
    df["message"]
    .astype(str)
    .apply(has_phone)
)

df["has_email"] = (
    df["message"]
    .astype(str)
    .apply(has_email)
)

df["has_urgent_language"] = (
    df["message"]
    .astype(str)
    .apply(
        lambda x:
        contains_any(
            x,
            URGENT_WORDS,
        )
    )
)

df["has_account_language"] = (
    df["message"]
    .astype(str)
    .apply(
        lambda x:
        contains_any(
            x,
            ACCOUNT_WORDS,
        )
    )
)

df["has_payment_language"] = (
    df["message"]
    .astype(str)
    .apply(
        lambda x:
        contains_any(
            x,
            PAYMENT_WORDS,
        )
    )
)

df["has_delivery_language"] = (
    df["message"]
    .astype(str)
    .apply(
        lambda x:
        contains_any(
            x,
            DELIVERY_WORDS,
        )
    )
)

df["has_reward_language"] = (
    df["message"]
    .astype(str)
    .apply(
        lambda x:
        contains_any(
            x,
            REWARD_WORDS,
        )
    )
)

df["possible_obfuscation"] = (
    df["message"]
    .astype(str)
    .apply(detect_obfuscation)
)


# ------------------------------------------------------------
# Error-only dataset
# ------------------------------------------------------------

errors = df[
    df["roberta_error"]
    | df["distilbert_error"]
].copy()


# ------------------------------------------------------------
# Print summary
# ------------------------------------------------------------

print("=" * 75)
print("SmishSentinel - Model Error Analysis")
print("=" * 75)
print()

print(
    f"Total validation messages: "
    f"{len(df):,}"
)

print(
    f"RoBERTa errors: "
    f"{df['roberta_error'].sum():,}"
)

print(
    f"DistilBERT errors: "
    f"{df['distilbert_error'].sum():,}"
)

print()

print("Error categories:")
print()

print(
    df["error_type"]
    .value_counts()
    .to_string()
)

print()


# ------------------------------------------------------------
# Feature statistics for errors
# ------------------------------------------------------------

print("=" * 75)
print("ERROR FEATURE ANALYSIS")
print("=" * 75)
print()

feature_columns = [
    "has_url",
    "has_phone",
    "has_email",
    "has_urgent_language",
    "has_account_language",
    "has_payment_language",
    "has_delivery_language",
    "has_reward_language",
    "possible_obfuscation",
]


for column in feature_columns:

    total_errors = int(
        errors[column].sum()
    )

    print(
        f"{column:30s}: "
        f"{total_errors:3d} / {len(errors):3d}"
    )


print()


# ------------------------------------------------------------
# False negatives
# ------------------------------------------------------------

false_negatives = errors[
    errors["true_label"] == 1
].copy()

print("=" * 75)
print(
    f"FALSE NEGATIVES "
    f"({len(false_negatives)})"
)
print("=" * 75)
print()

for _, row in false_negatives.iterrows():

    print(
        f"[{row['error_type']}] "
        f"ID={row['record_id']}"
    )

    print(
        f"Message: {row['message']}"
    )

    print(
        f"URL={row['has_url']} | "
        f"Phone={row['has_phone']} | "
        f"Urgent={row['has_urgent_language']} | "
        f"Account={row['has_account_language']} | "
        f"Payment={row['has_payment_language']} | "
        f"Delivery={row['has_delivery_language']} | "
        f"Reward={row['has_reward_language']} | "
        f"Obfuscation={row['possible_obfuscation']}"
    )

    print("-" * 75)


# ------------------------------------------------------------
# False positives
# ------------------------------------------------------------

false_positives = errors[
    errors["true_label"] == 0
].copy()

print()
print("=" * 75)
print(
    f"FALSE POSITIVES "
    f"({len(false_positives)})"
)
print("=" * 75)
print()

for _, row in false_positives.iterrows():

    print(
        f"[{row['error_type']}] "
        f"ID={row['record_id']}"
    )

    print(
        f"Message: {row['message']}"
    )

    print(
        f"URL={row['has_url']} | "
        f"Phone={row['has_phone']} | "
        f"Urgent={row['has_urgent_language']} | "
        f"Account={row['has_account_language']} | "
        f"Payment={row['has_payment_language']} | "
        f"Delivery={row['has_delivery_language']} | "
        f"Reward={row['has_reward_language']} | "
        f"Obfuscation={row['possible_obfuscation']}"
    )

    print("-" * 75)


# ------------------------------------------------------------
# Save complete error analysis
# ------------------------------------------------------------

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Summary JSON
# ------------------------------------------------------------

summary = {

    "validation_samples":
        int(len(df)),

    "roberta_errors":
        int(df["roberta_error"].sum()),

    "distilbert_errors":
        int(df["distilbert_error"].sum()),

    "error_categories":
        {
            str(key):
                int(value)

            for key, value
            in df["error_type"]
            .value_counts()
            .items()
        },

    "error_feature_counts":
        {
            column:
                int(errors[column].sum())

            for column
            in feature_columns
        },

    "false_negatives":
        int(len(false_negatives)),

    "false_positives":
        int(len(false_positives)),
}


with open(
    SUMMARY_JSON,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Final
# ------------------------------------------------------------

print()
print("=" * 75)
print("ERROR ANALYSIS COMPLETE")
print("=" * 75)
print()

print(
    f"Full report: {OUTPUT_CSV}"
)

print(
    f"Summary:     {SUMMARY_JSON}"
)

print()