"""
SmishSentinel - Final Held-Out Test Error Analysis

Analyzes predictions from the untouched final test set.

Input:
    results/metrics/final_test_predictions.csv

Outputs:
    results/metrics/final_test_error_analysis.csv
    results/metrics/final_test_error_summary.json

The script does NOT modify:
    - datasets
    - trained models
    - predictions
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    ROOT
    / "results"
    / "metrics"
    / "final_test_predictions.csv"
)

RESULT_DIR = (
    ROOT
    / "results"
    / "metrics"
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


ERROR_ANALYSIS_PATH = (
    RESULT_DIR
    / "final_test_error_analysis.csv"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "final_test_error_summary.json"
)


# ---------------------------------------------------------------------
# Keyword groups
# ---------------------------------------------------------------------

URL_PATTERN = re.compile(
    r"(https?://|www\.|hxxps?://|"
    r"\[\.\]|\(\.\)|\bdot\b)",
    re.IGNORECASE,
)

PHONE_PATTERN = re.compile(
    r"\b(?:\+?\d[\d\s().-]{7,}\d)\b"
)

EMAIL_PATTERN = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

URGENCY_TERMS = [
    "urgent",
    "urgently",
    "asap",
    "immediately",
    "act now",
    "hurry",
    "emergency",
    "right now",
    "quickly",
    "today",
    "within",
    "expires",
    "last chance",
]

ACCOUNT_TERMS = [
    "account",
    "bank",
    "banking",
    "login",
    "log in",
    "signin",
    "sign in",
    "password",
    "pin",
    "otp",
    "verification",
    "verify",
    "blocked",
    "locked",
    "security",
]

PAYMENT_TERMS = [
    "payment",
    "pay",
    "money",
    "cash",
    "transfer",
    "transaction",
    "invoice",
    "refund",
    "fee",
    "charge",
    "card",
    "credit",
    "debit",
]

DELIVERY_TERMS = [
    "parcel",
    "package",
    "delivery",
    "courier",
    "shipment",
    "shipping",
    "ups",
    "fedex",
    "dhl",
    "royal mail",
    "delivery details",
]

REWARD_TERMS = [
    "reward",
    "prize",
    "winner",
    "win",
    "gift",
    "voucher",
    "bonus",
    "claim",
    "airdrop",
]

FAMILY_TERMS = [
    "mum",
    "mom",
    "dad",
    "mama",
    "papa",
    "mother",
    "father",
    "son",
    "daughter",
    "brother",
    "sister",
]

MESSAGING_TERMS = [
    "whatsapp",
    "telegram",
    "signal",
    "messenger",
    "viber",
]

DEVICE_CHANGE_TERMS = [
    "new number",
    "new phone",
    "new mobile",
    "new device",
    "changed my number",
    "changed number",
    "damaged my phone",
    "lost my phone",
    "phone is broken",
    "my phone broke",
]

CALL_TERMS = [
    "call me",
    "call now",
    "give me a call",
    "phone me",
    "ring me",
]

REQUEST_TERMS = [
    "send",
    "share",
    "provide",
    "confirm",
    "reply",
    "contact",
    "message me",
    "click",
    "open",
    "visit",
]

OBFUSCATION_PATTERNS = [
    r"hxxp",
    r"\[\.\]",
    r"\(\.\)",
    r"0",
    r"1",
    r"3",
    r"4",
    r"5",
    r"@",
]


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def contains_any(
    text: str,
    terms: list[str],
) -> bool:

    text_lower = text.lower()

    return any(
        term.lower() in text_lower
        for term in terms
    )


def count_terms(
    text: str,
    terms: list[str],
) -> int:

    text_lower = text.lower()

    return sum(
        1
        for term in terms
        if term.lower() in text_lower
    )


def detect_url(
    text: str,
) -> bool:

    return bool(
        URL_PATTERN.search(text)
    )


def detect_phone(
    text: str,
) -> bool:

    return bool(
        PHONE_PATTERN.search(text)
    )


def detect_email(
    text: str,
) -> bool:

    return bool(
        EMAIL_PATTERN.search(text)
    )


def detect_obfuscation(
    text: str,
) -> bool:

    text_lower = text.lower()

    if "hxxp" in text_lower:
        return True

    if "[.]" in text_lower:
        return True

    if "(.)" in text_lower:
        return True

    # Look for common leetspeak patterns.
    leet_patterns = [
        r"\bacc0unt\b",
        r"\bver1fy\b",
        r"\bl0gin\b",
        r"\bpassw0rd\b",
        r"\bsecurr?ity\b",
    ]

    for pattern in leet_patterns:

        if re.search(
            pattern,
            text_lower,
        ):
            return True

    return False


def categorize_error(
    true_label: int,
    prediction: int,
    text: str,
) -> str:

    """
    Assign a broad research-oriented error category.

    This categorization is heuristic and is intended for
    exploratory error analysis, not ground-truth annotation.
    """

    if (
        true_label == prediction
    ):
        return "correct"

    url = detect_url(text)
    urgency = contains_any(
        text,
        URGENCY_TERMS,
    )
    account = contains_any(
        text,
        ACCOUNT_TERMS,
    )
    payment = contains_any(
        text,
        PAYMENT_TERMS,
    )
    delivery = contains_any(
        text,
        DELIVERY_TERMS,
    )
    reward = contains_any(
        text,
        REWARD_TERMS,
    )
    family = contains_any(
        text,
        FAMILY_TERMS,
    )
    messaging = contains_any(
        text,
        MESSAGING_TERMS,
    )
    device = contains_any(
        text,
        DEVICE_CHANGE_TERMS,
    )
    obfuscation = detect_obfuscation(
        text
    )

    # False negative:
    # actual smishing but predicted legitimate.
    if true_label == 1:

        if (
            family
            and (
                device
                or messaging
            )
        ):
            return "zero_link_social_engineering"

        if delivery:
            return "delivery_scam"

        if account or payment:
            return "financial_or_account"

        if reward:
            return "reward_or_gambling"

        if obfuscation:
            return "obfuscation"

        if url:
            return "url_based_smishing"

        if (
            urgency
            and len(text) < 80
        ):
            return "short_urgent_smishing"

        if len(text) < 50:
            return "short_or_ambiguous"

        return "other_smishing"

    # False positive:
    # actual legitimate but predicted smishing.
    if true_label == 0:

        if (
            account
            or payment
            or delivery
        ):
            return "legitimate_security_or_transaction_message"

        if len(text) < 50:
            return "short_or_ambiguous"

        if urgency:
            return "legitimate_urgent_language"

        if url:
            return "legitimate_url_message"

        return "other_legitimate"

    return "unknown"


def model_status(
    true_label: int,
    prediction: int,
) -> str:

    if prediction == true_label:
        return "correct"

    if (
        true_label == 0
        and prediction == 1
    ):
        return "false_positive"

    if (
        true_label == 1
        and prediction == 0
    ):
        return "false_negative"

    return "unknown"


# ---------------------------------------------------------------------
# Load predictions
# ---------------------------------------------------------------------

print("=" * 80)
print("SmishSentinel - Final Held-Out Test Error Analysis")
print("=" * 80)

print()

print(
    f"Loading predictions:"
)

print(
    PREDICTIONS_PATH
)


if not PREDICTIONS_PATH.exists():

    raise FileNotFoundError(
        f"Prediction file not found:\n"
        f"{PREDICTIONS_PATH}\n\n"
        f"Run evaluate_final_test.py first."
    )


df = pd.read_csv(
    PREDICTIONS_PATH
)


required_columns = [
    "record_id",
    "message",
    "true_label",
    "svm_prediction",
    "distilbert_prediction",
    "roberta_prediction",
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        "Missing required columns: "
        + ", ".join(
            missing_columns
        )
    )


print()

print(
    f"Loaded messages: {len(df)}"
)


# ---------------------------------------------------------------------
# Normalize prediction columns
# ---------------------------------------------------------------------

df["true_label"] = (
    df["true_label"]
    .astype(int)
)

df["svm_prediction"] = (
    df["svm_prediction"]
    .astype(int)
)

df["distilbert_prediction"] = (
    df["distilbert_prediction"]
    .astype(int)
)

df["roberta_prediction"] = (
    df["roberta_prediction"]
    .astype(int)
)


# ---------------------------------------------------------------------
# Model correctness
# ---------------------------------------------------------------------

df["svm_status"] = [
    model_status(
        true,
        pred,
    )
    for true, pred in zip(
        df["true_label"],
        df["svm_prediction"],
    )
]


df["distilbert_status"] = [
    model_status(
        true,
        pred,
    )
    for true, pred in zip(
        df["true_label"],
        df["distilbert_prediction"],
    )
]


df["roberta_status"] = [
    model_status(
        true,
        pred,
    )
    for true, pred in zip(
        df["true_label"],
        df["roberta_prediction"],
    )
]


# ---------------------------------------------------------------------
# Model disagreement
# ---------------------------------------------------------------------

df["all_models_agree"] = (
    (
        df["svm_prediction"]
        == df["distilbert_prediction"]
    )
    &
    (
        df["distilbert_prediction"]
        == df["roberta_prediction"]
    )
)


df["model_disagreement"] = (
    ~df["all_models_agree"]
)


df["roberta_distilbert_disagree"] = (
    df["roberta_prediction"]
    != df["distilbert_prediction"]
)


df["svm_distilbert_disagree"] = (
    df["svm_prediction"]
    != df["distilbert_prediction"]
)


df["svm_roberta_disagree"] = (
    df["svm_prediction"]
    != df["roberta_prediction"]
)


# ---------------------------------------------------------------------
# Message characteristics
# ---------------------------------------------------------------------

df["message_length"] = (
    df["message"]
    .astype(str)
    .str.len()
)


df["word_count"] = (
    df["message"]
    .astype(str)
    .str.split()
    .str.len()
)


df["has_url"] = [
    detect_url(
        text
    )
    for text in df["message"]
]


df["has_phone_number"] = [
    detect_phone(
        text
    )
    for text in df["message"]
]


df["has_email"] = [
    detect_email(
        text
    )
    for text in df["message"]
]


df["has_urgency"] = [
    contains_any(
        text,
        URGENCY_TERMS,
    )
    for text in df["message"]
]


df["has_account_context"] = [
    contains_any(
        text,
        ACCOUNT_TERMS,
    )
    for text in df["message"]
]


df["has_payment_context"] = [
    contains_any(
        text,
        PAYMENT_TERMS,
    )
    for text in df["message"]
]


df["has_delivery_context"] = [
    contains_any(
        text,
        DELIVERY_TERMS,
    )
    for text in df["message"]
]


df["has_reward_context"] = [
    contains_any(
        text,
        REWARD_TERMS,
    )
    for text in df["message"]
]


df["has_family_reference"] = [
    contains_any(
        text,
        FAMILY_TERMS,
    )
    for text in df["message"]
]


df["has_messaging_platform"] = [
    contains_any(
        text,
        MESSAGING_TERMS,
    )
    for text in df["message"]
]


df["has_device_change_context"] = [
    contains_any(
        text,
        DEVICE_CHANGE_TERMS,
    )
    for text in df["message"]
]


df["has_call_request"] = [
    contains_any(
        text,
        CALL_TERMS,
    )
    for text in df["message"]
]


df["has_action_request"] = [
    contains_any(
        text,
        REQUEST_TERMS,
    )
    for text in df["message"]
]


df["has_obfuscation"] = [
    detect_obfuscation(
        text
    )
    for text in df["message"]
]


# ---------------------------------------------------------------------
# Signal counts
# ---------------------------------------------------------------------

df["urgency_term_count"] = [
    count_terms(
        text,
        URGENCY_TERMS,
    )
    for text in df["message"]
]


df["account_term_count"] = [
    count_terms(
        text,
        ACCOUNT_TERMS,
    )
    for text in df["message"]
]


df["payment_term_count"] = [
    count_terms(
        text,
        PAYMENT_TERMS,
    )
    for text in df["message"]
]


df["delivery_term_count"] = [
    count_terms(
        text,
        DELIVERY_TERMS,
    )
    for text in df["message"]
]


# ---------------------------------------------------------------------
# Error categories
# ---------------------------------------------------------------------

df["roberta_error_category"] = [
    categorize_error(
        true,
        pred,
        text,
    )
    for true, pred, text in zip(
        df["true_label"],
        df["roberta_prediction"],
        df["message"],
    )
]


df["distilbert_error_category"] = [
    categorize_error(
        true,
        pred,
        text,
    )
    for true, pred, text in zip(
        df["true_label"],
        df["distilbert_prediction"],
        df["message"],
    )
]


df["svm_error_category"] = [
    categorize_error(
        true,
        pred,
        text,
    )
    for true, pred, text in zip(
        df["true_label"],
        df["svm_prediction"],
        df["message"],
    )
]


# ---------------------------------------------------------------------
# Error flags
# ---------------------------------------------------------------------

df["roberta_error"] = (
    df["roberta_prediction"]
    != df["true_label"]
)


df["distilbert_error"] = (
    df["distilbert_prediction"]
    != df["true_label"]
)


df["svm_error"] = (
    df["svm_prediction"]
    != df["true_label"]
)


df["roberta_false_positive"] = (
    (
        df["true_label"] == 0
    )
    &
    (
        df["roberta_prediction"] == 1
    )
)


df["roberta_false_negative"] = (
    (
        df["true_label"] == 1
    )
    &
    (
        df["roberta_prediction"] == 0
    )
)


df["distilbert_false_positive"] = (
    (
        df["true_label"] == 0
    )
    &
    (
        df["distilbert_prediction"] == 1
    )
)


df["distilbert_false_negative"] = (
    (
        df["true_label"] == 1
    )
    &
    (
        df["distilbert_prediction"] == 0
    )
)


df["svm_false_positive"] = (
    (
        df["true_label"] == 0
    )
    &
    (
        df["svm_prediction"] == 1
    )
)


df["svm_false_negative"] = (
    (
        df["true_label"] == 1
    )
    &
    (
        df["svm_prediction"] == 0
    )
)


# ---------------------------------------------------------------------
# Save detailed error analysis
# ---------------------------------------------------------------------

df.to_csv(
    ERROR_ANALYSIS_PATH,
    index=False,
)


# =====================================================================
# Summary statistics
# =====================================================================

total = len(df)


def count_status(
    column: str,
    value: str,
) -> int:

    return int(
        (
            df[column]
            == value
        ).sum()
    )


summary = {
    "dataset": "final_test.csv",

    "total_samples": total,

    "class_distribution": {
        "legitimate": int(
            (
                df["true_label"] == 0
            ).sum()
        ),
        "smishing": int(
            (
                df["true_label"] == 1
            ).sum()
        ),
    },

    "models": {
        "TF-IDF + Linear SVM": {
            "correct": int(
                (
                    df["svm_prediction"]
                    == df["true_label"]
                ).sum()
            ),
            "errors": int(
                df["svm_error"].sum()
            ),
            "false_positives": int(
                df["svm_false_positive"].sum()
            ),
            "false_negatives": int(
                df["svm_false_negative"].sum()
            ),
        },

        "DistilBERT": {
            "correct": int(
                (
                    df["distilbert_prediction"]
                    == df["true_label"]
                ).sum()
            ),
            "errors": int(
                df["distilbert_error"].sum()
            ),
            "false_positives": int(
                df[
                    "distilbert_false_positive"
                ].sum()
            ),
            "false_negatives": int(
                df[
                    "distilbert_false_negative"
                ].sum()
            ),
        },

        "RoBERTa": {
            "correct": int(
                (
                    df["roberta_prediction"]
                    == df["true_label"]
                ).sum()
            ),
            "errors": int(
                df["roberta_error"].sum()
            ),
            "false_positives": int(
                df[
                    "roberta_false_positive"
                ].sum()
            ),
            "false_negatives": int(
                df[
                    "roberta_false_negative"
                ].sum()
            ),
        },
    },

    "model_disagreement": {
        "all_models_agree": int(
            df["all_models_agree"].sum()
        ),
        "at_least_one_disagreement": int(
            df[
                "model_disagreement"
            ].sum()
        ),
        "roberta_vs_distilbert": int(
            df[
                "roberta_distilbert_disagree"
            ].sum()
        ),
        "svm_vs_distilbert": int(
            df[
                "svm_distilbert_disagree"
            ].sum()
        ),
        "svm_vs_roberta": int(
            df[
                "svm_roberta_disagree"
            ].sum()
        ),
    },

    "message_characteristics": {
        "with_url": int(
            df["has_url"].sum()
        ),
        "with_phone_number": int(
            df["has_phone_number"].sum()
        ),
        "with_email": int(
            df["has_email"].sum()
        ),
        "with_urgency": int(
            df["has_urgency"].sum()
        ),
        "with_account_context": int(
            df[
                "has_account_context"
            ].sum()
        ),
        "with_payment_context": int(
            df[
                "has_payment_context"
            ].sum()
        ),
        "with_delivery_context": int(
            df[
                "has_delivery_context"
            ].sum()
        ),
        "with_reward_context": int(
            df[
                "has_reward_context"
            ].sum()
        ),
        "with_family_reference": int(
            df[
                "has_family_reference"
            ].sum()
        ),
        "with_messaging_platform": int(
            df[
                "has_messaging_platform"
            ].sum()
        ),
        "with_device_change_context": int(
            df[
                "has_device_change_context"
            ].sum()
        ),
        "with_call_request": int(
            df[
                "has_call_request"
            ].sum()
        ),
        "with_action_request": int(
            df[
                "has_action_request"
            ].sum()
        ),
        "with_obfuscation": int(
            df[
                "has_obfuscation"
            ].sum()
        ),
    },

    "roberta_error_categories": {},

    "distilbert_error_categories": {},

    "svm_error_categories": {},
}


# ---------------------------------------------------------------------
# Category summaries
# ---------------------------------------------------------------------

for model_name, column in [
    (
        "roberta_error_categories",
        "roberta_error_category",
    ),
    (
        "distilbert_error_categories",
        "distilbert_error_category",
    ),
    (
        "svm_error_categories",
        "svm_error_category",
    ),
]:

    error_only = df[
        df[column] != "correct"
    ]

    counts = (
        error_only[column]
        .value_counts()
        .to_dict()
    )

    summary[model_name] = {
        str(
            key
        ): int(
            value
        )
        for key, value in counts.items()
    }


# ---------------------------------------------------------------------
# RoBERTa false-negative categories
# ---------------------------------------------------------------------

roberta_fn = df[
    df["roberta_false_negative"]
].copy()


summary[
    "roberta_false_negative_categories"
] = {
    str(key): int(value)
    for key, value in (
        roberta_fn[
            "roberta_error_category"
        ]
        .value_counts()
        .to_dict()
        .items()
    )
}


# ---------------------------------------------------------------------
# RoBERTa false-positive categories
# ---------------------------------------------------------------------

roberta_fp = df[
    df["roberta_false_positive"]
].copy()


summary[
    "roberta_false_positive_categories"
] = {
    str(key): int(value)
    for key, value in (
        roberta_fp[
            "roberta_error_category"
        ]
        .value_counts()
        .to_dict()
        .items()
    )
}


# ---------------------------------------------------------------------
# Error overlap
# ---------------------------------------------------------------------

summary[
    "error_overlap"
] = {
    "all_three_models_correct": int(
        (
            ~df["svm_error"]
            & ~df["distilbert_error"]
            & ~df["roberta_error"]
        ).sum()
    ),

    "all_three_models_wrong": int(
        (
            df["svm_error"]
            & df["distilbert_error"]
            & df["roberta_error"]
        ).sum()
    ),

    "roberta_only_error": int(
        (
            df["roberta_error"]
            & ~df["distilbert_error"]
            & ~df["svm_error"]
        ).sum()
    ),

    "distilbert_only_error": int(
        (
            df["distilbert_error"]
            & ~df["roberta_error"]
            & ~df["svm_error"]
        ).sum()
    ),

    "svm_only_error": int(
        (
            df["svm_error"]
            & ~df["roberta_error"]
            & ~df["distilbert_error"]
        ).sum()
    ),

    "roberta_and_distilbert_wrong": int(
        (
            df["roberta_error"]
            & df["distilbert_error"]
            & ~df["svm_error"]
        ).sum()
    ),

    "roberta_and_svm_wrong": int(
        (
            df["roberta_error"]
            & df["svm_error"]
            & ~df["distilbert_error"]
        ).sum()
    ),

    "distilbert_and_svm_wrong": int(
        (
            df["distilbert_error"]
            & df["svm_error"]
            & ~df["roberta_error"]
        ).sum()
    ),
}


# ---------------------------------------------------------------------
# Error characteristic analysis
# ---------------------------------------------------------------------

def characteristic_error_count(
    error_mask: pd.Series,
    feature_column: str,
) -> int:

    return int(
        (
            error_mask
            & df[feature_column]
        ).sum()
    )


roberta_error_mask = (
    df["roberta_error"]
)


summary[
    "roberta_error_characteristics"
] = {
    "errors_with_url": (
        characteristic_error_count(
            roberta_error_mask,
            "has_url",
        )
    ),

    "errors_with_urgency": (
        characteristic_error_count(
            roberta_error_mask,
            "has_urgency",
        )
    ),

    "errors_with_account_context": (
        characteristic_error_count(
            roberta_error_mask,
            "has_account_context",
        )
    ),

    "errors_with_payment_context": (
        characteristic_error_count(
            roberta_error_mask,
            "has_payment_context",
        )
    ),

    "errors_with_delivery_context": (
        characteristic_error_count(
            roberta_error_mask,
            "has_delivery_context",
        )
    ),

    "errors_with_family_reference": (
        characteristic_error_count(
            roberta_error_mask,
            "has_family_reference",
        )
    ),

    "errors_with_messaging_platform": (
        characteristic_error_count(
            roberta_error_mask,
            "has_messaging_platform",
        )
    ),

    "errors_with_device_change_context": (
        characteristic_error_count(
            roberta_error_mask,
            "has_device_change_context",
        )
    ),

    "errors_with_obfuscation": (
        characteristic_error_count(
            roberta_error_mask,
            "has_obfuscation",
        )
    ),
}


# ---------------------------------------------------------------------
# Short-message analysis
# ---------------------------------------------------------------------

short_50 = (
    df["message_length"] < 50
)

short_80 = (
    df["message_length"] < 80
)

summary[
    "message_length_analysis"
] = {
    "under_50_total": int(
        short_50.sum()
    ),

    "under_80_total": int(
        short_80.sum()
    ),

    "roberta_errors_under_50": int(
        (
            roberta_error_mask
            & short_50
        ).sum()
    ),

    "roberta_errors_under_80": int(
        (
            roberta_error_mask
            & short_80
        ).sum()
    ),

    "roberta_false_negatives_under_50": int(
        (
            df["roberta_false_negative"]
            & short_50
        ).sum()
    ),

    "roberta_false_negatives_under_80": int(
        (
            df["roberta_false_negative"]
            & short_80
        ).sum()
    ),
}


# ---------------------------------------------------------------------
# Save JSON summary
# ---------------------------------------------------------------------

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# =====================================================================
# Console output
# =====================================================================

print()

print("=" * 80)
print("FINAL TEST ERROR SUMMARY")
print("=" * 80)

print()

print(
    f"Total test messages: "
    f"{total}"
)


print()

print("MODEL ERRORS")
print("-" * 80)


for model_name, stats in summary[
    "models"
].items():

    print()

    print(
        model_name
    )

    print(
        f"  Correct          : "
        f"{stats['correct']}"
    )

    print(
        f"  Errors           : "
        f"{stats['errors']}"
    )

    print(
        f"  False positives  : "
        f"{stats['false_positives']}"
    )

    print(
        f"  False negatives  : "
        f"{stats['false_negatives']}"
    )


print()

print(
    "MODEL DISAGREEMENT"
)

print("-" * 80)

print(
    f"All models agree           : "
    f"{summary['model_disagreement']['all_models_agree']}"
)

print(
    f"At least one disagreement  : "
    f"{summary['model_disagreement']['at_least_one_disagreement']}"
)

print(
    f"RoBERTa vs DistilBERT      : "
    f"{summary['model_disagreement']['roberta_vs_distilbert']}"
)

print(
    f"SVM vs DistilBERT          : "
    f"{summary['model_disagreement']['svm_vs_distilbert']}"
)

print(
    f"SVM vs RoBERTa             : "
    f"{summary['model_disagreement']['svm_vs_roberta']}"
)


print()

print(
    "RoBERTa FALSE NEGATIVE CATEGORIES"
)

print("-" * 80)

if summary[
    "roberta_false_negative_categories"
]:

    for category, count in (
        summary[
            "roberta_false_negative_categories"
        ].items()
    ):

        print(
            f"{category:45s} "
            f"{count}"
        )

else:

    print(
        "No RoBERTa false negatives."
    )


print()

print(
    "RoBERTa FALSE POSITIVE CATEGORIES"
)

print("-" * 80)

if summary[
    "roberta_false_positive_categories"
]:

    for category, count in (
        summary[
            "roberta_false_positive_categories"
        ].items()
    ):

        print(
            f"{category:45s} "
            f"{count}"
        )

else:

    print(
        "No RoBERTa false positives."
    )


print()

print(
    "RoBERTa ERROR CHARACTERISTICS"
)

print("-" * 80)

for key, value in summary[
    "roberta_error_characteristics"
].items():

    print(
        f"{key:45s} "
        f"{value}"
    )


print()

print(
    "MESSAGE LENGTH"
)

print("-" * 80)

for key, value in summary[
    "message_length_analysis"
].items():

    print(
        f"{key:45s} "
        f"{value}"
    )


print()

print("=" * 80)

print(
    "Saved detailed error analysis:"
)

print(
    ERROR_ANALYSIS_PATH
)

print()

print(
    "Saved JSON summary:"
)

print(
    SUMMARY_PATH
)

print()

print("=" * 80)
print(
    "Final test error analysis completed."
)
print("=" * 80)