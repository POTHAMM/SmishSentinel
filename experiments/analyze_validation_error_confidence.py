from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message


INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "final_validation.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "validation_error_confidence_analysis.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "validation_error_confidence_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def classify_error(true_label, prediction):

    if true_label == 1 and prediction == 0:
        return "false_negative"

    if true_label == 0 and prediction == 1:
        return "false_positive"

    return "correct"


def confidence_band(probability):

    distance = abs(
        probability - 0.5
    )

    if distance <= 0.15:
        return "borderline"

    if distance <= 0.30:
        return "moderate"

    return "high"


print("=" * 78)
print("SmishSentinel - Validation Error Confidence Analysis")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

errors = []

for index, row in df.iterrows():

    if index % 250 == 0:
        print(
            f"Processing {index}/{len(df)}..."
        )

    message = str(row["message"])
    true_label = int(row["label"])

    analysis = analyze_message(
        message
    )

    text_result = analysis[
        "text_analysis"
    ]

    probability = float(
        text_result[
            "smishing_score"
        ]
    )

    prediction = (
        1
        if probability >= 0.5
        else 0
    )

    error_type = classify_error(
        true_label,
        prediction,
    )

    if error_type == "correct":
        continue

    social = analysis[
        "social_engineering_analysis"
    ]

    url = analysis[
        "url_analysis"
    ]

    preprocessing = analysis[
        "preprocessing"
    ]

    errors.append(
        {
            "record_index": index,

            "record_id": row.get(
                "record_id",
                index,
            ),

            "true_label":
                true_label,

            "prediction":
                prediction,

            "error_type":
                error_type,

            "roberta_probability":
                probability,

            "confidence":
                confidence_band(
                    probability
                ),

            "message_length":
                len(message),

            "has_url":
                bool(
                    preprocessing.get(
                        "urls",
                        [],
                    )
                    or preprocessing.get(
                        "reconstructed_urls",
                        [],
                    )
                ),

            "obfuscation":
                bool(
                    preprocessing.get(
                        "obfuscation_detected",
                        False,
                    )
                ),

            "social_risk":
                float(
                    social.get(
                        "risk_score",
                        0.0,
                    )
                ),

            "social_level":
                social.get(
                    "risk_level",
                    "low",
                ),

            "url_risk":
                float(
                    url.get(
                        "risk_score",
                        0.0,
                    )
                ),

            "url_level":
                url.get(
                    "risk_level",
                    "low",
                ),

            "message":
                message,
        }
    )


error_df = pd.DataFrame(
    errors
)

error_df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8",
)


summary = {
    "validation_samples":
        int(len(df)),

    "total_errors":
        int(len(error_df)),

    "false_positives":
        int(
            (
                error_df["error_type"]
                == "false_positive"
            ).sum()
        ),

    "false_negatives":
        int(
            (
                error_df["error_type"]
                == "false_negative"
            ).sum()
        ),

    "confidence_distribution": {},

    "error_length_statistics": {},

    "context_signal_coverage": {},

    "false_positive_analysis": {},

    "false_negative_analysis": {},
}


for error_type in [
    "false_positive",
    "false_negative",
]:

    subset = error_df[
        error_df["error_type"]
        == error_type
    ]

    if len(subset) == 0:
        continue

    summary[
        "confidence_distribution"
    ][error_type] = (
        subset[
            "confidence"
        ]
        .value_counts()
        .to_dict()
    )

    summary[
        "error_length_statistics"
    ][error_type] = {
        "count":
            int(len(subset)),

        "mean_length":
            float(
                subset[
                    "message_length"
                ].mean()
            ),

        "median_length":
            float(
                subset[
                    "message_length"
                ].median()
            ),

        "under_50_chars":
            int(
                (
                    subset[
                        "message_length"
                    ] < 50
                ).sum()
            ),

        "under_100_chars":
            int(
                (
                    subset[
                        "message_length"
                    ] < 100
                ).sum()
            ),
    }

    summary[
        "context_signal_coverage"
    ][error_type] = {
        "url":
            int(
                subset[
                    "has_url"
                ].sum()
            ),

        "obfuscation":
            int(
                subset[
                    "obfuscation"
                ].sum()
            ),

        "social_risk_ge_040":
            int(
                (
                    subset[
                        "social_risk"
                    ] >= 0.40
                ).sum()
            ),

        "social_risk_ge_070":
            int(
                (
                    subset[
                        "social_risk"
                    ] >= 0.70
                ).sum()
            ),
    }


with OUTPUT_JSON.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


print("\n" + "=" * 78)
print("ERROR SUMMARY")
print("=" * 78)

print(
    f"Total errors : "
    f"{len(error_df)}"
)

print(
    f"False positives : "
    f"{summary['false_positives']}"
)

print(
    f"False negatives : "
    f"{summary['false_negatives']}"
)


print("\n" + "=" * 78)
print("ERROR DETAILS")
print("=" * 78)

if len(error_df):

    for _, row in error_df.iterrows():

        print("\n" + "-" * 78)

        print(
            f"Type       : "
            f"{row['error_type']}"
        )

        print(
            f"Probability: "
            f"{row['roberta_probability']:.6f}"
        )

        print(
            f"Confidence : "
            f"{row['confidence']}"
        )

        print(
            f"Length     : "
            f"{row['message_length']}"
        )

        print(
            f"Social risk: "
            f"{row['social_risk']:.3f} "
            f"({row['social_level']})"
        )

        print(
            f"URL risk   : "
            f"{row['url_risk']:.3f} "
            f"({row['url_level']})"
        )

        print(
            f"Obfuscation: "
            f"{row['obfuscation']}"
        )

        print(
            f"Message    : "
            f"{row['message']}"
        )


print("\n" + "=" * 78)
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nAnalysis complete.")
print("=" * 78)