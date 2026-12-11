from pathlib import Path
import pandas as pd
import json
import re


# ============================================================
# SmishSentinel - Error Category Analysis
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "model_error_analysis.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "categorized_model_errors.csv"
)

OUTPUT_JSON = (
    PROJECT_ROOT
    / "results"
    / "metrics"
    / "error_category_summary.json"
)


# ------------------------------------------------------------
# Load error analysis
# ------------------------------------------------------------

df = pd.read_csv(INPUT)

errors = df[
    (df["roberta_error"])
    | (df["distilbert_error"])
].copy()


# ------------------------------------------------------------
# Category detection
# ------------------------------------------------------------

def contains(text, terms):
    text = str(text).lower()
    return any(term in text for term in terms)


def categorize(message):

    text = str(message).lower()

    # 1. Zero-link social engineering
    if contains(text, [
        "mum",
        "mom",
        "mama",
        "papa",
        "dad",
        "father",
        "mother",
        "new number",
        "new phone",
        "whatsapp me",
        "save my",
        "this is my number",
        "temp number",
        "temporary number",
    ]):
        return "zero_link_social_engineering"

    # 2. Obfuscation / adversarial text
    if contains(text, [
        "hxxp",
        "[.]",
        "c0ck",
        "cas1n",
        "sl0t",
        "w1n",
        "0",
        "1",
        "*",
        "&amp;",
    ]) and re.search(r"[a-zA-Z]", text):

        # Avoid treating every normal number as obfuscation.
        suspicious_patterns = [
            r"[a-z]0[a-z]",
            r"[a-z]1[a-z]",
            r"[*#&]{2,}",
            r"hxxp",
            r"\[.\]",
            r"c0ck",
            r"cas1n",
            r"sl0t",
            r"w1n",
        ]

        if any(
            re.search(pattern, text)
            for pattern in suspicious_patterns
        ):
            return "obfuscation"

    # 3. Delivery / parcel scams
    if contains(text, [
        "parcel",
        "delivery",
        "courier",
        "shipment",
        "luggage",
        "ups hub",
        "deliver your",
        "tracking",
    ]):
        return "delivery_scam"

    # 4. Financial / account
    if contains(text, [
        "bank",
        "account",
        "upi",
        "payment",
        "transaction",
        "sort code",
        "acc no",
        "password",
        "pin",
        "verify",
        "security",
    ]):
        return "financial_or_account"

    # 5. Reward / gambling
    if contains(text, [
        "reward",
        "winner",
        "win",
        "won",
        "prize",
        "airdrop",
        "casino",
        "c0ckfight",
        "slots",
        "draws",
        "lucky",
    ]):
        return "reward_or_gambling"

    # 6. Urgency / pressure
    if contains(text, [
        "urgent",
        "asap",
        "immediately",
        "act now",
        "right now",
        "final warning",
        "expires",
        "deadline",
    ]):
        return "urgency_or_pressure"

    # 7. Very short / ambiguous
    if len(text.strip()) <= 25:
        return "short_or_ambiguous"

    # 8. Conversational / interpersonal
    if contains(text, [
        "hey",
        "hi ",
        "hello",
        "how are you",
        "what's up",
        "whats up",
        "are you ok",
        "are you busy",
        "call",
        "love",
        "x",
    ]):
        return "conversational"

    # 9. Legitimate security warning
    if contains(text, [
        "protect yourself",
        "never share",
        "security warning",
        "e-threat",
        "never asks",
        "sensitive information",
    ]):
        return "legitimate_security_message"

    return "other"


errors["error_category"] = errors[
    "message"
].apply(categorize)


# ------------------------------------------------------------
# Refine category using existing feature information
# ------------------------------------------------------------

def refine_category(row):

    category = row["error_category"]

    message = str(
        row["message"]
    ).lower()

    # Security-warning messages are legitimate FP cases.
    if (
        row["true_label"] == 0
        and (
            "protect yourself" in message
            or "never share" in message
            or "e-threat" in message
        )
    ):
        return "legitimate_security_message"

    # Strong zero-link conversational pattern.
    if (
        row["true_label"] == 1
        and (
            "new phone" in message
            or "new number" in message
            or "whatsapp me" in message
            or "hi dad" in message
            or "hey mum" in message
            or "hey mom" in message
        )
    ):
        return "zero_link_social_engineering"

    return category


errors["error_category"] = errors.apply(
    refine_category,
    axis=1,
)


# ------------------------------------------------------------
# Model-specific error flags
# ------------------------------------------------------------

errors["roberta_error_type"] = "Correct"

errors.loc[
    errors["roberta_error"]
    & (errors["true_label"] == 1),
    "roberta_error_type"
] = "False Negative"

errors.loc[
    errors["roberta_error"]
    & (errors["true_label"] == 0),
    "roberta_error_type"
] = "False Positive"


errors["distilbert_error_type"] = "Correct"

errors.loc[
    errors["distilbert_error"]
    & (errors["true_label"] == 1),
    "distilbert_error_type"
] = "False Negative"

errors.loc[
    errors["distilbert_error"]
    & (errors["true_label"] == 0),
    "distilbert_error_type"
] = "False Positive"


# ------------------------------------------------------------
# Print categorized messages
# ------------------------------------------------------------

print("=" * 80)
print("SmishSentinel - Categorized Model Errors")
print("=" * 80)
print()

print(
    f"Unique error messages: "
    f"{len(errors)}"
)

print()

print("Category distribution:")
print()

print(
    errors["error_category"]
    .value_counts()
    .to_string()
)

print()


# ------------------------------------------------------------
# Category × model analysis
# ------------------------------------------------------------

print("=" * 80)
print("CATEGORY × MODEL ERROR ANALYSIS")
print("=" * 80)
print()

category_model = pd.crosstab(
    errors["error_category"],
    [
        errors["roberta_error_type"],
        errors["distilbert_error_type"],
    ],
)

print(
    category_model.to_string()
)

print()


# ------------------------------------------------------------
# Cleaner model-specific table
# ------------------------------------------------------------

summary_rows = []

categories = sorted(
    errors["error_category"].unique()
)

for category in categories:

    subset = errors[
        errors["error_category"] == category
    ]

    summary_rows.append({
        "category": category,

        "unique_errors":
            len(subset),

        "roberta_errors":
            int(subset["roberta_error"].sum()),

        "distilbert_errors":
            int(subset["distilbert_error"].sum()),

        "both_models":
            int(
                (
                    subset["roberta_error"]
                    & subset["distilbert_error"]
                ).sum()
            ),

        "false_negatives":
            int(
                (
                    (subset["true_label"] == 1)
                    & (
                        subset["roberta_error"]
                        | subset["distilbert_error"]
                    )
                ).sum()
            ),

        "false_positives":
            int(
                (
                    (subset["true_label"] == 0)
                    & (
                        subset["roberta_error"]
                        | subset["distilbert_error"]
                    )
                ).sum()
            ),
    })


summary_df = pd.DataFrame(
    summary_rows
)


print("=" * 80)
print("SUMMARY TABLE")
print("=" * 80)
print()

print(
    summary_df.to_string(
        index=False
    )
)

print()


# ------------------------------------------------------------
# Print each category with messages
# ------------------------------------------------------------

print("=" * 80)
print("MESSAGES BY ERROR CATEGORY")
print("=" * 80)

for category in categories:

    subset = errors[
        errors["error_category"] == category
    ]

    print()
    print("-" * 80)
    print(
        f"CATEGORY: {category}"
    )
    print("-" * 80)

    for _, row in subset.iterrows():

        print(
            f"ID: {row['record_id']}"
        )

        print(
            f"True label: "
            f"{'Smishing' if row['true_label'] == 1 else 'Legitimate'}"
        )

        print(
            f"RoBERTa: "
            f"{row['roberta_error_type']}"
        )

        print(
            f"DistilBERT: "
            f"{row['distilbert_error_type']}"
        )

        print(
            f"Message: {row['message']}"
        )

        print()


# ------------------------------------------------------------
# Save categorized errors
# ------------------------------------------------------------

errors.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Save JSON summary
# ------------------------------------------------------------

json_summary = {
    "unique_error_messages":
        int(len(errors)),

    "category_distribution":
        {
            str(k): int(v)
            for k, v in
            errors[
                "error_category"
            ]
            .value_counts()
            .items()
        },

    "category_summary":
        summary_rows,
}


with open(
    OUTPUT_JSON,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        json_summary,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Final
# ------------------------------------------------------------

print("=" * 80)
print("CATEGORIZATION COMPLETE")
print("=" * 80)
print()

print(
    f"CSV: {OUTPUT_CSV}"
)

print(
    f"JSON: {OUTPUT_JSON}"
)

print()