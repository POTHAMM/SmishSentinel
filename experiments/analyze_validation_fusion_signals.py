"""
SmishSentinel - Validation Fusion Signal Analysis

Purpose
-------
Analyze where contextual signals occur relative to frozen RoBERTa
probabilities on the validation set.

This is NOT another fusion-weight tuning experiment.

Questions answered:
    1. How many validation messages are borderline for RoBERTa?
    2. How many borderline messages contain social-engineering signals?
    3. How many contain obfuscation?
    4. Are contextual signals more common in correct or incorrect cases?
    5. Do contextual signals point toward the correct label?
    6. Why does the current fusion fail to change many decisions?

IMPORTANT
---------
- Uses ONLY final_validation.csv.
- final_test.csv is never loaded.
- No model retraining.
- No parameter tuning.
- No modification of datasets.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import confusion_matrix

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ---------------------------------------------------------------------
# PROJECT ROOT
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------
# SMISHSENTINEL COMPONENTS
# ---------------------------------------------------------------------

from app.preprocessing.normalizer import normalize_message
from app.detectors.social_engineering import (
    analyze_social_engineering,
)
from app.detectors.url_detector import (
    analyze_urls,
)


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

VALIDATION_PATH = (
    ROOT
    / "datasets"
    / "processed"
    / "final_validation.csv"
)

MODEL_PATH = (
    ROOT
    / "models"
    / "final_roberta"
)

OUTPUT_DIR = (
    ROOT
    / "results"
    / "metrics"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "validation_fusion_signal_analysis.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "validation_fusion_signal_analysis.json"
)

OUTPUT_BORDERLINE = (
    OUTPUT_DIR
    / "validation_borderline_cases.csv"
)


# ---------------------------------------------------------------------
# MODEL SETTINGS
# ---------------------------------------------------------------------

MAX_LENGTH = 128
BATCH_SIZE = 16


# ---------------------------------------------------------------------
# CURRENT FUSION SETTINGS
# ---------------------------------------------------------------------
#
# These are the currently implemented/default values.
# We are analyzing them, NOT tuning them.
# ---------------------------------------------------------------------

TEXT_WEIGHT = 0.60
SOCIAL_WEIGHT = 0.20
URL_WEIGHT = 0.15
OBFUSCATION_WEIGHT = 0.05

FUSION_THRESHOLD = 0.70

ROBERTA_THRESHOLD = 0.50


# ---------------------------------------------------------------------
# ANALYSIS WINDOWS
# ---------------------------------------------------------------------
#
# Borderline cases are divided into increasingly narrow probability
# bands around the 0.50 classifier threshold.
# ---------------------------------------------------------------------

BORDERLINE_BANDS = {
    "very_uncertain_0.40_0.60": (
        0.40,
        0.60,
    ),

    "uncertain_0.30_0.70": (
        0.30,
        0.70,
    ),

    "moderate_0.20_0.80": (
        0.20,
        0.80,
    ),
}


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def safe_float(value: Any) -> float:
    try:
        return float(value)

    except (TypeError, ValueError):
        return 0.0


def load_model():
    """Load frozen RoBERTa."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"RoBERTa model not found:\n"
            f"{MODEL_PATH}"
        )

    print()
    print(
        "Loading frozen RoBERTa..."
    )

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_PATH
        )
    )

    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            MODEL_PATH
        )
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)
    model.eval()

    print(
        f"Device: {device}"
    )

    if device.type == "cuda":
        print(
            f"GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    return (
        tokenizer,
        model,
        device,
    )


def run_roberta(
    messages: list[str],
    tokenizer,
    model,
    device,
) -> list[float]:
    """Generate frozen RoBERTa smishing probabilities."""

    probabilities = []

    total = len(messages)

    print()
    print(
        "Running frozen RoBERTa..."
    )

    with torch.inference_mode():

        for start in range(
            0,
            total,
            BATCH_SIZE,
        ):

            end = min(
                start + BATCH_SIZE,
                total,
            )

            batch = messages[
                start:end
            ]

            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value
                in encoded.items()
            }

            outputs = model(
                **encoded
            )

            batch_probabilities = (
                torch.softmax(
                    outputs.logits,
                    dim=-1,
                )[:, 1]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            probabilities.extend(
                float(value)
                for value
                in batch_probabilities
            )

            processed = end

            if (
                processed % 1000 == 0
                or processed == total
            ):
                print(
                    f"Processed "
                    f"{processed}/{total}"
                )

    return probabilities


def calculate_fusion_score(
    text_score: float,
    social_score: float,
    url_score: float,
    obfuscation_score: float,
) -> float:
    """Calculate the currently implemented weighted fusion score."""

    score = (
        TEXT_WEIGHT
        * text_score
        +
        SOCIAL_WEIGHT
        * social_score
        +
        URL_WEIGHT
        * url_score
        +
        OBFUSCATION_WEIGHT
        * obfuscation_score
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


def signal_direction(
    score: float,
    threshold: float = 0.40,
) -> str:
    """
    Convert an auxiliary detector score into a simple direction.

    >= threshold:
        contextual evidence is active.

    otherwise:
        no meaningful contextual evidence.
    """

    if score >= threshold:
        return "active"

    return "inactive"


def get_error_type(
    true_label: int,
    prediction: int,
) -> str:

    if (
        true_label == 0
        and prediction == 0
    ):
        return "correct_legitimate"

    if (
        true_label == 1
        and prediction == 1
    ):
        return "correct_smishing"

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


def calculate_band_statistics(
    df: pd.DataFrame,
    lower: float,
    upper: float,
) -> dict[str, Any]:

    subset = df[
        (
            df[
                "roberta_probability"
            ] >= lower
        )
        &
        (
            df[
                "roberta_probability"
            ] <= upper
        )
    ]

    if len(subset) == 0:
        return {
            "count": 0,
            "accuracy": None,
            "social_active": 0,
            "url_active": 0,
            "obfuscation_active": 0,
            "context_active": 0,
        }

    accuracy = float(
        (
            subset[
                "roberta_prediction"
            ]
            ==
            subset[
                "true_label"
            ]
        ).mean()
    )

    social_active = int(
        (
            subset[
                "social_engineering_score"
            ]
            >= 0.40
        ).sum()
    )

    url_active = int(
        (
            subset[
                "url_risk_score"
            ]
            >= 0.40
        ).sum()
    )

    obfuscation_active = int(
        (
            subset[
                "obfuscation_score"
            ]
            > 0.0
        ).sum()
    )

    context_active = int(
        (
            (
                subset[
                    "social_engineering_score"
                ]
                >= 0.40
            )
            |
            (
                subset[
                    "url_risk_score"
                ]
                >= 0.40
            )
            |
            (
                subset[
                    "obfuscation_score"
                ]
                > 0.0
            )
        ).sum()
    )

    return {
        "count": int(len(subset)),
        "accuracy": accuracy,
        "social_active": social_active,
        "url_active": url_active,
        "obfuscation_active":
            obfuscation_active,
        "context_active":
            context_active,
    }


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    print("=" * 80)
    print(
        "SmishSentinel - Validation Fusion Signal Analysis"
    )
    print("=" * 80)

    print()
    print(
        "FINAL TEST SET IS LOCKED."
    )

    print(
        "This experiment uses ONLY final_validation.csv."
    )

    # -----------------------------------------------------------------
    # SAFETY CHECK
    # -----------------------------------------------------------------

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation set not found:\n"
            f"{VALIDATION_PATH}"
        )

    if (
        "final_test"
        in str(VALIDATION_PATH).lower()
    ):
        raise RuntimeError(
            "SAFETY CHECK FAILED."
        )

    # -----------------------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------------------

    df = pd.read_csv(
        VALIDATION_PATH
    )

    required_columns = {
        "record_id",
        "message",
        "label",
    }

    missing = (
        required_columns
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(
                sorted(missing)
            )
        )

    df["label"] = (
        df["label"]
        .astype(int)
    )

    messages = (
        df["message"]
        .astype(str)
        .tolist()
    )

    true_labels = (
        df["label"]
        .astype(int)
        .tolist()
    )

    print()
    print(
        "VALIDATION SET"
    )

    print("-" * 80)

    print(
        f"Total messages : "
        f"{len(df)}"
    )

    print(
        f"Legitimate     : "
        f"{int((df['label'] == 0).sum())}"
    )

    print(
        f"Smishing       : "
        f"{int((df['label'] == 1).sum())}"
    )

    # -----------------------------------------------------------------
    # MODEL
    # -----------------------------------------------------------------

    (
        tokenizer,
        model,
        device,
    ) = load_model()

    probabilities = run_roberta(
        messages,
        tokenizer,
        model,
        device,
    )

    if len(probabilities) != len(df):
        raise RuntimeError(
            "Probability count mismatch."
        )

    # -----------------------------------------------------------------
    # AUXILIARY DETECTORS
    # -----------------------------------------------------------------

    print()
    print(
        "Running contextual detectors..."
    )

    social_scores = []
    url_scores = []
    obfuscation_scores = []

    social_signals = []
    url_signals = []

    for index, message in enumerate(
        messages
    ):

        preprocessing = (
            normalize_message(
                message
            )
        )

        normalized_text = (
            preprocessing[
                "normalized_text"
            ]
        )

        # -------------------------------------------------------------
        # Social engineering
        # -------------------------------------------------------------

        social_result = (
            analyze_social_engineering(
                normalized_text
            )
        )

        social_score = safe_float(
            social_result.get(
                "risk_score",
                0.0,
            )
        )

        signals = social_result.get(
            "signals",
            [],
        )

        if not isinstance(
            signals,
            list,
        ):
            signals = []

        # -------------------------------------------------------------
        # URL
        # -------------------------------------------------------------

        urls = list(
            preprocessing.get(
                "urls",
                [],
            )
        )

        reconstructed_urls = list(
            preprocessing.get(
                "reconstructed_urls",
                [],
            )
        )

        all_urls = list(
            dict.fromkeys(
                urls
                + reconstructed_urls
            )
        )

        url_result = analyze_urls(
            all_urls
        )

        url_score = safe_float(
            url_result.get(
                "risk_score",
                0.0,
            )
        )

        url_signal_list = (
            url_result.get(
                "signals",
                [],
            )
        )

        if not isinstance(
            url_signal_list,
            list,
        ):
            url_signal_list = []

        # -------------------------------------------------------------
        # Obfuscation
        # -------------------------------------------------------------

        obfuscation_detected = bool(
            preprocessing.get(
                "obfuscation_detected",
                False,
            )
        )

        obfuscation_score = (
            1.0
            if obfuscation_detected
            else 0.0
        )

        social_scores.append(
            social_score
        )

        url_scores.append(
            url_score
        )

        obfuscation_scores.append(
            obfuscation_score
        )

        social_signals.append(
            signals
        )

        url_signals.append(
            url_signal_list
        )

        if (
            (index + 1) % 1000 == 0
            or index + 1 == len(messages)
        ):
            print(
                f"Processed "
                f"{index + 1}/"
                f"{len(messages)}"
            )

    # -----------------------------------------------------------------
    # BUILD ANALYSIS DATAFRAME
    # -----------------------------------------------------------------

    analysis_df = pd.DataFrame(
        {
            "record_id":
                df["record_id"].tolist(),

            "message":
                messages,

            "true_label":
                true_labels,

            "roberta_probability":
                probabilities,

            "roberta_prediction": [
                int(
                    probability
                    >= ROBERTA_THRESHOLD
                )
                for probability
                in probabilities
            ],

            "social_engineering_score":
                social_scores,

            "url_risk_score":
                url_scores,

            "obfuscation_score":
                obfuscation_scores,

            "social_signals":
                [
                    "|".join(
                        signals
                    )
                    for signals
                    in social_signals
                ],

            "url_signals":
                [
                    "|".join(
                        signals
                    )
                    for signals
                    in url_signals
                ],
        }
    )

    # -----------------------------------------------------------------
    # ERROR CHARACTERISTICS
    # -----------------------------------------------------------------

    analysis_df[
        "error_type"
    ] = [
        get_error_type(
            int(true_label),
            int(prediction),
        )
        for true_label, prediction
        in zip(
            analysis_df[
                "true_label"
            ],
            analysis_df[
                "roberta_prediction"
            ],
        )
    ]

    analysis_df[
        "context_active"
    ] = (
        (
            analysis_df[
                "social_engineering_score"
            ]
            >= 0.40
        )
        |
        (
            analysis_df[
                "url_risk_score"
            ]
            >= 0.40
        )
        |
        (
            analysis_df[
                "obfuscation_score"
            ]
            > 0.0
        )
    )

    analysis_df[
        "fusion_score"
    ] = [
        calculate_fusion_score(
            text_score=
                float(probabilities[i]),

            social_score=
                float(social_scores[i]),

            url_score=
                float(url_scores[i]),

            obfuscation_score=
                float(
                    obfuscation_scores[i]
                ),
        )
        for i in range(
            len(analysis_df)
        )
    ]

    analysis_df[
        "fusion_prediction"
    ] = (
        analysis_df[
            "fusion_score"
        ]
        >= FUSION_THRESHOLD
    ).astype(int)

    analysis_df[
        "fusion_error_type"
    ] = [
        get_error_type(
            int(true_label),
            int(prediction),
        )
        for true_label, prediction
        in zip(
            analysis_df[
                "true_label"
            ],
            analysis_df[
                "fusion_prediction"
            ],
        )
    ]

    # -----------------------------------------------------------------
    # BORDERLINE BANDS
    # -----------------------------------------------------------------

    band_results = {}

    for name, (
        lower,
        upper,
    ) in BORDERLINE_BANDS.items():

        band_results[name] = (
            calculate_band_statistics(
                analysis_df,
                lower,
                upper,
            )
        )

    # -----------------------------------------------------------------
    # CONTEXTUAL SIGNAL PERFORMANCE
    # -----------------------------------------------------------------

    context_subset = analysis_df[
        analysis_df[
            "context_active"
        ]
    ]

    no_context_subset = analysis_df[
        ~analysis_df[
            "context_active"
        ]
    ]

    def subset_accuracy(
        subset: pd.DataFrame,
    ):
        if len(subset) == 0:
            return None

        return float(
            (
                subset[
                    "roberta_prediction"
                ]
                ==
                subset[
                    "true_label"
                ]
            ).mean()
        )

    # -----------------------------------------------------------------
    # SIGNAL COUNTS
    # -----------------------------------------------------------------

    social_active_mask = (
        analysis_df[
            "social_engineering_score"
        ]
        >= 0.40
    )

    url_active_mask = (
        analysis_df[
            "url_risk_score"
        ]
        >= 0.40
    )

    obfuscation_mask = (
        analysis_df[
            "obfuscation_score"
        ]
        > 0.0
    )

    # -----------------------------------------------------------------
    # ERROR + SIGNAL CROSS TABULATION
    # -----------------------------------------------------------------

    error_signal_table = {}

    for error_type in [
        "correct_legitimate",
        "correct_smishing",
        "false_positive",
        "false_negative",
    ]:

        subset = analysis_df[
            analysis_df[
                "error_type"
            ]
            == error_type
        ]

        error_signal_table[
            error_type
        ] = {
            "total":
                int(len(subset)),

            "social_active":
                int(
                    (
                        subset[
                            "social_engineering_score"
                        ]
                        >= 0.40
                    ).sum()
                ),

            "url_active":
                int(
                    (
                        subset[
                            "url_risk_score"
                        ]
                        >= 0.40
                    ).sum()
                ),

            "obfuscation_active":
                int(
                    (
                        subset[
                            "obfuscation_score"
                        ]
                        > 0.0
                    ).sum()
                ),

            "context_active":
                int(
                    subset[
                        "context_active"
                    ].sum()
                ),
        }

    # -----------------------------------------------------------------
    # BORDERLINE CASES
    # -----------------------------------------------------------------

    borderline_mask = (
        analysis_df[
            "roberta_probability"
        ]
        .between(
            0.20,
            0.80,
            inclusive="both",
        )
    )

    borderline_df = (
        analysis_df[
            borderline_mask
        ]
        .copy()
    )

    # -----------------------------------------------------------------
    # ACTIVE CONTEXT CASES
    # -----------------------------------------------------------------

    context_cases = (
        analysis_df[
            analysis_df[
                "context_active"
            ]
        ]
        .copy()
    )

    # -----------------------------------------------------------------
    # CONTEXT + BORDERLINE
    # -----------------------------------------------------------------

    borderline_context_df = (
        analysis_df[
            borderline_mask
            &
            analysis_df[
                "context_active"
            ]
        ]
        .copy()
    )

    # -----------------------------------------------------------------
    # CONTEXTUAL SIGNALS ON ERRORS
    # -----------------------------------------------------------------

    error_df = analysis_df[
        analysis_df[
            "error_type"
        ].isin(
            [
                "false_positive",
                "false_negative",
            ]
        )
    ]

    errors_with_context = (
        int(
            error_df[
                "context_active"
            ].sum()
        )
    )

    # -----------------------------------------------------------------
    # PRINT MAIN RESULTS
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "VALIDATION SIGNAL ANALYSIS"
    )
    print("=" * 80)

    print()
    print(
        "ROBERTA PROBABILITY DISTRIBUTION"
    )

    print("-" * 80)

    print(
        f"Minimum : "
        f"{min(probabilities):.6f}"
    )

    print(
        f"Maximum : "
        f"{max(probabilities):.6f}"
    )

    print(
        f"Mean    : "
        f"{np.mean(probabilities):.6f}"
    )

    print(
        f"Median  : "
        f"{np.median(probabilities):.6f}"
    )

    print(
        f"Std Dev : "
        f"{np.std(probabilities):.6f}"
    )

    print()
    print(
        "SIGNAL COVERAGE"
    )

    print("-" * 80)

    print(
        f"Social engineering >= 0.40 : "
        f"{int(social_active_mask.sum())}"
    )

    print(
        f"URL risk >= 0.40           : "
        f"{int(url_active_mask.sum())}"
    )

    print(
        f"Obfuscation detected       : "
        f"{int(obfuscation_mask.sum())}"
    )

    print(
        f"Any contextual signal      : "
        f"{int(analysis_df['context_active'].sum())}"
    )

    print()
    print(
        "BORDERLINE PROBABILITY BANDS"
    )

    print("-" * 80)

    for name, result in (
        band_results.items()
    ):

        print()
        print(
            name
        )

        print(
            f"  Messages              : "
            f"{result['count']}"
        )

        accuracy = (
            result["accuracy"]
        )

        if accuracy is None:
            print(
                "  RoBERTa accuracy      : N/A"
            )

        else:
            print(
                f"  RoBERTa accuracy      : "
                f"{accuracy * 100:.2f}%"
            )

        print(
            f"  Social active         : "
            f"{result['social_active']}"
        )

        print(
            f"  URL active            : "
            f"{result['url_active']}"
        )

        print(
            f"  Obfuscation active     : "
            f"{result['obfuscation_active']}"
        )

        print(
            f"  Any context           : "
            f"{result['context_active']}"
        )

    print()
    print(
        "CONTEXTUAL SIGNAL VS ROBERTA"
    )

    print("-" * 80)

    print(
        f"Messages with context : "
        f"{len(context_subset)}"
    )

    print(
        f"Accuracy with context : "
        f"{subset_accuracy(context_subset) * 100:.2f}%"
        if len(context_subset)
        else
        "Accuracy with context : N/A"
    )

    print(
        f"Messages without context : "
        f"{len(no_context_subset)}"
    )

    print(
        f"Accuracy without context : "
        f"{subset_accuracy(no_context_subset) * 100:.2f}%"
        if len(no_context_subset)
        else
        "Accuracy without context : N/A"
    )

    print()
    print(
        "ERRORS WITH CONTEXTUAL SIGNALS"
    )

    print("-" * 80)

    print(
        f"Total RoBERTa errors       : "
        f"{len(error_df)}"
    )

    print(
        f"Errors with context        : "
        f"{errors_with_context}"
    )

    print()
    print(
        "ERROR × SIGNAL TABLE"
    )

    print("-" * 80)

    print(
        f"{'Error type':<24}"
        f"{'Total':>8}"
        f"{'Social':>10}"
        f"{'URL':>8}"
        f"{'Obfusc.':>10}"
        f"{'Context':>10}"
    )

    print("-" * 80)

    for error_type, values in (
        error_signal_table.items()
    ):

        print(
            f"{error_type:<24}"
            f"{values['total']:>8}"
            f"{values['social_active']:>10}"
            f"{values['url_active']:>8}"
            f"{values['obfuscation_active']:>10}"
            f"{values['context_active']:>10}"
        )

    print()
    print(
        "BORDERLINE + CONTEXT"
    )

    print("-" * 80)

    print(
        f"Borderline messages (0.20-0.80): "
        f"{len(borderline_df)}"
    )

    print(
        f"Borderline + context: "
        f"{len(borderline_context_df)}"
    )

    if len(borderline_context_df):

        print()
        print(
            "Examples:"
        )

        for _, row in (
            borderline_context_df
            .sort_values(
                "roberta_probability"
            )
            .head(15)
            .iterrows()
        ):

            print()
            print(
                f"{row['record_id']}"
            )

            print(
                f"  True label       : "
                f"{row['true_label']}"
            )

            print(
                f"  RoBERTa prob     : "
                f"{row['roberta_probability']:.6f}"
            )

            print(
                f"  RoBERTa pred     : "
                f"{row['roberta_prediction']}"
            )

            print(
                f"  Social score     : "
                f"{row['social_engineering_score']:.3f}"
            )

            print(
                f"  URL score        : "
                f"{row['url_risk_score']:.3f}"
            )

            print(
                f"  Obfuscation      : "
                f"{int(row['obfuscation_score'])}"
            )

            print(
                f"  Fusion score     : "
                f"{row['fusion_score']:.6f}"
            )

            print(
                f"  Fusion pred      : "
                f"{row['fusion_prediction']}"
            )

            print(
                f"  Error             : "
                f"{row['error_type']}"
            )

            print(
                f"  Message           : "
                f"{row['message'][:250]}"
            )

    # -----------------------------------------------------------------
    # SAVE FULL ANALYSIS
    # -----------------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    analysis_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    borderline_df.to_csv(
        OUTPUT_BORDERLINE,
        index=False,
    )

    # -----------------------------------------------------------------
    # CONFUSION MATRICES
    # -----------------------------------------------------------------

    roberta_cm = (
        confusion_matrix(
            true_labels,
            analysis_df[
                "roberta_prediction"
            ],
            labels=[0, 1],
        )
        .tolist()
    )

    fusion_cm = (
        confusion_matrix(
            true_labels,
            analysis_df[
                "fusion_prediction"
            ],
            labels=[0, 1],
        )
        .tolist()
    )

    # -----------------------------------------------------------------
    # SUMMARY JSON
    # -----------------------------------------------------------------

    summary = {
        "experiment":
            "Validation fusion signal analysis",

        "validation_only":
            True,

        "test_set_used":
            False,

        "validation_set": {
            "path":
                str(VALIDATION_PATH),

            "total":
                int(len(df)),

            "legitimate":
                int(
                    (
                        df["label"] == 0
                    ).sum()
                ),

            "smishing":
                int(
                    (
                        df["label"] == 1
                    ).sum()
                ),
        },

        "fusion_configuration_analyzed": {
            "text_weight":
                TEXT_WEIGHT,

            "social_weight":
                SOCIAL_WEIGHT,

            "url_weight":
                URL_WEIGHT,

            "obfuscation_weight":
                OBFUSCATION_WEIGHT,

            "roberta_threshold":
                ROBERTA_THRESHOLD,

            "fusion_threshold":
                FUSION_THRESHOLD,
        },

        "roberta_probability_distribution": {
            "minimum":
                float(
                    np.min(
                        probabilities
                    )
                ),

            "maximum":
                float(
                    np.max(
                        probabilities
                    )
                ),

            "mean":
                float(
                    np.mean(
                        probabilities
                    )
                ),

            "median":
                float(
                    np.median(
                        probabilities
                    )
                ),

            "std_dev":
                float(
                    np.std(
                        probabilities
                    )
                ),
        },

        "signal_coverage": {
            "social_engineering":
                int(
                    social_active_mask.sum()
                ),

            "url":
                int(
                    url_active_mask.sum()
                ),

            "obfuscation":
                int(
                    obfuscation_mask.sum()
                ),

            "any_context":
                int(
                    analysis_df[
                        "context_active"
                    ].sum()
                ),
        },

        "borderline_bands":
            band_results,

        "context_vs_no_context": {
            "with_context_count":
                int(
                    len(context_subset)
                ),

            "with_context_accuracy":
                subset_accuracy(
                    context_subset
                ),

            "without_context_count":
                int(
                    len(no_context_subset)
                ),

            "without_context_accuracy":
                subset_accuracy(
                    no_context_subset
                ),
        },

        "error_signal_table":
            error_signal_table,

        "borderline_analysis": {
            "borderline_count":
                int(
                    len(borderline_df)
                ),

            "borderline_context_count":
                int(
                    len(
                        borderline_context_df
                    )
                ),
        },

        "confusion_matrices": {
            "roberta":
                roberta_cm,

            "fusion":
                fusion_cm,
        },

        "outputs": {
            "full_analysis":
                str(OUTPUT_CSV),

            "borderline_cases":
                str(
                    OUTPUT_BORDERLINE
                ),

            "summary":
                str(OUTPUT_JSON),
        },
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        import json

        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------------------
    # FINAL OUTPUT
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "ANALYSIS COMPLETE"
    )
    print("=" * 80)

    print()
    print(
        "Saved:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        OUTPUT_BORDERLINE
    )

    print(
        OUTPUT_JSON
    )

    print()
    print(
        "FINAL TEST SET REMAINS UNTOUCHED."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()