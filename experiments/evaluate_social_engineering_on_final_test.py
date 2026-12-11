"""
SmishSentinel - Social Engineering Layer Evaluation
on the Final Held-Out Test Set

Purpose
-------
Evaluate whether the existing social-engineering
detector can identify difficult cases missed by RoBERTa.

This is an analysis experiment only.

It does NOT:
    - retrain RoBERTa
    - modify RoBERTa
    - modify the test dataset
    - modify the risk fusion engine
    - modify predictions

Input
-----
results/metrics/final_test_error_analysis.csv

Outputs
-------
results/metrics/final_test_social_engineering_analysis.csv
results/metrics/final_test_social_engineering_summary.json
"""

from __future__ import annotations

# ---------------------------------------------------------------------
# Add project root to Python import path
# ---------------------------------------------------------------------

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------
# Standard imports
# ---------------------------------------------------------------------

import json

import pandas as pd

from app.detectors.social_engineering import (
    analyze_social_engineering,
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

INPUT_PATH = (
    ROOT
    / "results"
    / "metrics"
    / "final_test_error_analysis.csv"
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


OUTPUT_CSV = (
    RESULT_DIR
    / "final_test_social_engineering_analysis.csv"
)

OUTPUT_JSON = (
    RESULT_DIR
    / "final_test_social_engineering_summary.json"
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Existing social-engineering detector thresholds.
#
# These values are NOT used to change the detector.
# They are only used to classify the detector's existing output.

HIGH_THRESHOLD = 0.70
MEDIUM_THRESHOLD = 0.40


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def risk_level(
    score: float,
) -> str:

    if score >= HIGH_THRESHOLD:
        return "high"

    if score >= MEDIUM_THRESHOLD:
        return "medium"

    return "low"


def is_meaningful_signal(
    score: float,
) -> bool:

    """
    A meaningful signal is defined as medium or high risk.

    This is an analytical definition for this experiment.
    It does not modify the detector itself.
    """

    return score >= MEDIUM_THRESHOLD


def safe_bool(
    value,
) -> bool:

    if isinstance(
        value,
        bool,
    ):
        return value

    return bool(value)


# ---------------------------------------------------------------------
# Load error-analysis dataset
# ---------------------------------------------------------------------

print("=" * 80)
print(
    "SmishSentinel - Social Engineering Evaluation"
)
print(
    "Final Held-Out Test Set"
)
print("=" * 80)

print()

print(
    "Loading:"
)

print(
    INPUT_PATH
)


if not INPUT_PATH.exists():

    raise FileNotFoundError(
        f"\nInput file not found:\n"
        f"{INPUT_PATH}\n\n"
        f"Run analyze_final_test_errors.py first."
    )


df = pd.read_csv(
    INPUT_PATH
)


required_columns = [
    "record_id",
    "message",
    "true_label",
    "roberta_prediction",
    "roberta_error",
    "roberta_false_positive",
    "roberta_false_negative",
    "roberta_error_category",
]


missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]


if missing_columns:

    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(
            f"- {column}"
            for column in missing_columns
        )
    )


print()

print(
    f"Loaded messages: {len(df)}"
)


# ---------------------------------------------------------------------
# Select RoBERTa errors
# ---------------------------------------------------------------------

error_df = df[
    df["roberta_error"]
].copy().reset_index(
    drop=True
)


print()

print(
    f"RoBERTa errors: "
    f"{len(error_df)}"
)

print(
    f"RoBERTa false negatives: "
    f"{int(error_df['roberta_false_negative'].sum())}"
)

print(
    f"RoBERTa false positives: "
    f"{int(error_df['roberta_false_positive'].sum())}"
)


# ---------------------------------------------------------------------
# Run social-engineering detector
# ---------------------------------------------------------------------

print()

print(
    "Running social-engineering detector..."
)


analysis_rows = []


for _, row in error_df.iterrows():

    message = str(
        row["message"]
    )


    result = analyze_social_engineering(
        message
    )


    score = float(
        result.get(
            "risk_score",
            0.0,
        )
    )


    level = risk_level(
        score
    )


    signals = result.get(
        "signals",
        [],
    )


    explanations = result.get(
        "explanations",
        [],
    )


    if signals is None:
        signals = []


    if explanations is None:
        explanations = []


    meaningful = (
        is_meaningful_signal(
            score
        )
    )


    analysis_rows.append(
        {
            "record_id": row[
                "record_id"
            ],

            "message": message,

            "true_label": int(
                row["true_label"]
            ),

            "roberta_prediction": int(
                row["roberta_prediction"]
            ),

            "roberta_error_category": (
                row[
                    "roberta_error_category"
                ]
            ),

            "roberta_false_negative": (
                safe_bool(
                    row[
                        "roberta_false_negative"
                    ]
                )
            ),

            "roberta_false_positive": (
                safe_bool(
                    row[
                        "roberta_false_positive"
                    ]
                )
            ),

            "message_length": len(
                message
            ),

            "social_engineering_score": round(
                score,
                4,
            ),

            "social_engineering_level": (
                level
            ),

            "meaningful_social_engineering_signal": (
                meaningful
            ),

            "signals": (
                " | ".join(
                    str(signal)
                    for signal in signals
                )
            ),

            "explanations": (
                " | ".join(
                    str(explanation)
                    for explanation in explanations
                )
            ),
        }
    )


# ---------------------------------------------------------------------
# Create analysis dataframe
# ---------------------------------------------------------------------

analysis_df = pd.DataFrame(
    analysis_rows
)


# ---------------------------------------------------------------------
# Save detailed analysis
# ---------------------------------------------------------------------

analysis_df.to_csv(
    OUTPUT_CSV,
    index=False,
)


# =====================================================================
# Overall statistics
# =====================================================================

total_errors = len(
    analysis_df
)


false_negatives = analysis_df[
    analysis_df[
        "roberta_false_negative"
    ]
].copy()


false_positives = analysis_df[
    analysis_df[
        "roberta_false_positive"
    ]
].copy()


fn_meaningful = (
    false_negatives[
        "meaningful_social_engineering_signal"
    ]
    .sum()
)


fp_meaningful = (
    false_positives[
        "meaningful_social_engineering_signal"
    ]
    .sum()
)


fn_high = (
    (
        false_negatives[
            "social_engineering_level"
        ]
        == "high"
    ).sum()
)


fn_medium = (
    (
        false_negatives[
            "social_engineering_level"
        ]
        == "medium"
    ).sum()
)


fn_low = (
    (
        false_negatives[
            "social_engineering_level"
        ]
        == "low"
    ).sum()
)


fp_high = (
    (
        false_positives[
            "social_engineering_level"
        ]
        == "high"
    ).sum()
)


fp_medium = (
    (
        false_positives[
            "social_engineering_level"
        ]
        == "medium"
    ).sum()
)


fp_low = (
    (
        false_positives[
            "social_engineering_level"
        ]
        == "low"
    ).sum()
)


# ---------------------------------------------------------------------
# Coverage percentages
# ---------------------------------------------------------------------

if len(false_negatives) > 0:

    fn_meaningful_percentage = (
        fn_meaningful
        / len(false_negatives)
        * 100
    )

else:

    fn_meaningful_percentage = 0.0


if len(false_positives) > 0:

    fp_meaningful_percentage = (
        fp_meaningful
        / len(false_positives)
        * 100
    )

else:

    fp_meaningful_percentage = 0.0


# =====================================================================
# Category-level analysis
# =====================================================================

category_summary = {}


for category in sorted(
    false_negatives[
        "roberta_error_category"
    ].dropna().unique()
):

    category_df = false_negatives[
        false_negatives[
            "roberta_error_category"
        ]
        == category
    ]


    meaningful_count = int(
        category_df[
            "meaningful_social_engineering_signal"
        ].sum()
    )


    high_count = int(
        (
            category_df[
                "social_engineering_level"
            ]
            == "high"
        ).sum()
    )


    medium_count = int(
        (
            category_df[
                "social_engineering_level"
            ]
            == "medium"
        ).sum()
    )


    low_count = int(
        (
            category_df[
                "social_engineering_level"
            ]
            == "low"
        ).sum()
    )


    category_summary[
        category
    ] = {
        "total_false_negatives": int(
            len(category_df)
        ),

        "meaningful_signal_count": (
            meaningful_count
        ),

        "meaningful_signal_percentage": round(
            (
                meaningful_count
                / len(category_df)
                * 100
            )
            if len(category_df) > 0
            else 0.0,
            2,
        ),

        "high": high_count,

        "medium": medium_count,

        "low": low_count,
    }


# =====================================================================
# Zero-link analysis
# =====================================================================

zero_link_categories = {
    "zero_link_social_engineering",
}


zero_link_mask = false_negatives[
    "roberta_error_category"
].isin(
    zero_link_categories
)


zero_link_df = false_negatives[
    zero_link_mask
].copy()


zero_link_meaningful = int(
    zero_link_df[
        "meaningful_social_engineering_signal"
    ].sum()
)


zero_link_high = int(
    (
        zero_link_df[
            "social_engineering_level"
        ]
        == "high"
    ).sum()
)


zero_link_medium = int(
    (
        zero_link_df[
            "social_engineering_level"
        ]
        == "medium"
    ).sum()
)


zero_link_low = int(
    (
        zero_link_df[
            "social_engineering_level"
        ]
        == "low"
    ).sum()
)


if len(zero_link_df) > 0:

    zero_link_coverage = (
        zero_link_meaningful
        / len(zero_link_df)
        * 100
    )

else:

    zero_link_coverage = 0.0


# =====================================================================
# Signal frequency
# =====================================================================

signal_counts = {}


for signals_text in analysis_df[
    "signals"
].fillna(""):

    if not signals_text:
        continue


    for signal in signals_text.split(
        " | "
    ):

        if not signal:
            continue

        signal_counts[
            signal
        ] = (
            signal_counts.get(
                signal,
                0,
            )
            + 1
        )


signal_counts = dict(
    sorted(
        signal_counts.items(),
        key=lambda item: (
            -item[1],
            item[0],
        ),
    )
)


# =====================================================================
# Score statistics
# =====================================================================

def score_statistics(
    subset: pd.DataFrame,
) -> dict:

    if len(subset) == 0:

        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "minimum": 0.0,
            "maximum": 0.0,
        }


    scores = subset[
        "social_engineering_score"
    ]


    return {
        "count": int(
            len(scores)
        ),

        "mean": round(
            float(
                scores.mean()
            ),
            4,
        ),

        "median": round(
            float(
                scores.median()
            ),
            4,
        ),

        "minimum": round(
            float(
                scores.min()
            ),
            4,
        ),

        "maximum": round(
            float(
                scores.max()
            ),
            4,
        ),
    }


# =====================================================================
# Build final summary
# =====================================================================

summary = {

    "experiment": (
        "Existing social-engineering detector "
        "evaluated on RoBERTa errors from the "
        "untouched final held-out test set."
    ),

    "input": str(
        INPUT_PATH
    ),

    "total_test_messages": int(
        len(df)
    ),

    "roberta_errors": int(
        total_errors
    ),

    "roberta_false_negatives": int(
        len(false_negatives)
    ),

    "roberta_false_positives": int(
        len(false_positives)
    ),

    "meaningful_signal_definition": (
        "Social-engineering risk score >= 0.40 "
        "(medium or high)"
    ),

    "false_negative_analysis": {

        "total": int(
            len(false_negatives)
        ),

        "high": int(
            fn_high
        ),

        "medium": int(
            fn_medium
        ),

        "low": int(
            fn_low
        ),

        "meaningful_signal_count": int(
            fn_meaningful
        ),

        "meaningful_signal_percentage": round(
            fn_meaningful_percentage,
            2,
        ),

        "score_statistics": score_statistics(
            false_negatives
        ),
    },

    "false_positive_analysis": {

        "total": int(
            len(false_positives)
        ),

        "high": int(
            fp_high
        ),

        "medium": int(
            fp_medium
        ),

        "low": int(
            fp_low
        ),

        "meaningful_signal_count": int(
            fp_meaningful
        ),

        "meaningful_signal_percentage": round(
            fp_meaningful_percentage,
            2,
        ),

        "score_statistics": score_statistics(
            false_positives
        ),
    },

    "false_negative_category_analysis": (
        category_summary
    ),

    "zero_link_analysis": {

        "zero_link_false_negatives": int(
            len(zero_link_df)
        ),

        "meaningful_signal_count": int(
            zero_link_meaningful
        ),

        "meaningful_signal_percentage": round(
            zero_link_coverage,
            2,
        ),

        "high": int(
            zero_link_high
        ),

        "medium": int(
            zero_link_medium
        ),

        "low": int(
            zero_link_low
        ),
    },

    "signal_frequency_on_roberta_errors": (
        signal_counts
    ),
}


# ---------------------------------------------------------------------
# Save JSON
# ---------------------------------------------------------------------

with open(
    OUTPUT_JSON,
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
print(
    "SOCIAL-ENGINEERING ANALYSIS RESULTS"
)
print("=" * 80)

print()

print(
    f"RoBERTa errors: "
    f"{total_errors}"
)

print(
    f"RoBERTa false negatives: "
    f"{len(false_negatives)}"
)

print(
    f"RoBERTa false positives: "
    f"{len(false_positives)}"
)


print()

print(
    "FALSE NEGATIVES"
)

print("-" * 80)

print(
    f"High social-engineering signal   : "
    f"{fn_high}"
)

print(
    f"Medium social-engineering signal : "
    f"{fn_medium}"
)

print(
    f"Low social-engineering signal    : "
    f"{fn_low}"
)

print()

print(
    f"Meaningful signal (>= 0.40)      : "
    f"{fn_meaningful}"
)

print(
    f"Meaningful coverage              : "
    f"{fn_meaningful_percentage:.2f}%"
)


print()

print(
    "FALSE POSITIVES"
)

print("-" * 80)

print(
    f"High social-engineering signal   : "
    f"{fp_high}"
)

print(
    f"Medium social-engineering signal : "
    f"{fp_medium}"
)

print(
    f"Low social-engineering signal    : "
    f"{fp_low}"
)

print()

print(
    f"Meaningful signal (>= 0.40)      : "
    f"{fp_meaningful}"
)

print(
    f"Meaningful coverage              : "
    f"{fp_meaningful_percentage:.2f}%"
)


print()

print(
    "ROBERTA FALSE-NEGATIVE CATEGORIES"
)

print("-" * 80)

for category, stats in (
    category_summary.items()
):

    print()

    print(
        category
    )

    print(
        f"  Total FNs           : "
        f"{stats['total_false_negatives']}"
    )

    print(
        f"  Meaningful signal   : "
        f"{stats['meaningful_signal_count']}"
    )

    print(
        f"  Coverage            : "
        f"{stats['meaningful_signal_percentage']:.2f}%"
    )

    print(
        f"  High                : "
        f"{stats['high']}"
    )

    print(
        f"  Medium              : "
        f"{stats['medium']}"
    )

    print(
        f"  Low                 : "
        f"{stats['low']}"
    )


print()

print(
    "ZERO-LINK SOCIAL ENGINEERING"
)

print("-" * 80)

print(
    f"Zero-link RoBERTa FNs   : "
    f"{len(zero_link_df)}"
)

print(
    f"Meaningful signals      : "
    f"{zero_link_meaningful}"
)

print(
    f"Coverage                : "
    f"{zero_link_coverage:.2f}%"
)

print(
    f"High                    : "
    f"{zero_link_high}"
)

print(
    f"Medium                  : "
    f"{zero_link_medium}"
)

print(
    f"Low                     : "
    f"{zero_link_low}"
)


print()

print(
    "SOCIAL-ENGINEERING SIGNAL FREQUENCY"
)

print("-" * 80)

if signal_counts:

    for signal, count in (
        signal_counts.items()
    ):

        print(
            f"{signal:40s} "
            f"{count}"
        )

else:

    print(
        "No signals detected."
    )


print()

print("=" * 80)

print(
    "Saved detailed analysis:"
)

print(
    OUTPUT_CSV
)

print()

print(
    "Saved summary:"
)

print(
    OUTPUT_JSON
)

print()

print("=" * 80)

print(
    "Social-engineering evaluation completed."
)

print("=" * 80)