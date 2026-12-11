"""
SmishSentinel - Probability-Based Fusion Evaluation

Purpose
-------
Evaluate whether continuous RoBERTa confidence scores combined with
contextual security signals provide additional classification value.

Pipeline
--------
Final held-out test set
        |
        v
   Frozen RoBERTa
        |
        | actual smishing probability
        |
        +--------------------+
        |                    |
        v                    v
Social Engineering       URL Intelligence
        |                    |
        |                    |
        +---------+----------+
                  |
                  v
           Obfuscation
                  |
                  v
          Existing Risk Fusion
                  |
                  v
       SAFE / SUSPICIOUS / SMISHING

IMPORTANT
---------
- RoBERTa is NOT retrained.
- The final test set is NOT modified.
- Existing detectors are NOT modified.
- Existing fusion weights are NOT modified.
- Existing fusion thresholds are NOT modified.
- No threshold tuning is performed on the test set.
- This is an evaluation of the already-defined architecture.

Comparison
----------
1. RoBERTa probability-based binary decision
2. RoBERTa probability + contextual fusion
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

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
from app.detectors.social_engineering import analyze_social_engineering
from app.detectors.url_detector import analyze_urls
from app.fusion.risk_engine import fuse_risk


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

TEST_PATH = (
    ROOT
    / "datasets"
    / "processed"
    / "final_test.csv"
)

MODEL_PATH = (
    ROOT
    / "models"
    / "final_roberta"
)

OUTPUT_CSV = (
    ROOT
    / "results"
    / "metrics"
    / "probability_fusion_predictions.csv"
)

OUTPUT_JSON = (
    ROOT
    / "results"
    / "metrics"
    / "probability_fusion_summary.json"
)


# ---------------------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------------------

MAX_LENGTH = 128
BATCH_SIZE = 16

# Existing fusion decision thresholds.
# These are NOT optimized in this experiment.
SMISHING_THRESHOLD = 0.70
SUSPICIOUS_THRESHOLD = 0.40


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def safe_float(value: Any) -> float:
    """Safely convert a value to float."""

    try:
        return float(value)

    except (TypeError, ValueError):

        return 0.0


def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    """Calculate binary classification metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "total_errors": int(
            fp + fn
        ),
    }


def print_metrics(
    title: str,
    metrics: dict[str, Any],
) -> None:
    """Print metrics."""

    print()
    print(title)
    print("-" * 80)

    print(
        f"Accuracy          : "
        f"{metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Precision         : "
        f"{metrics['precision'] * 100:.4f}%"
    )

    print(
        f"Recall            : "
        f"{metrics['recall'] * 100:.4f}%"
    )

    print(
        f"F1 Score          : "
        f"{metrics['f1'] * 100:.4f}%"
    )

    print(
        f"False positives   : "
        f"{metrics['false_positives']}"
    )

    print(
        f"False negatives   : "
        f"{metrics['false_negatives']}"
    )

    print(
        f"Total errors      : "
        f"{metrics['total_errors']}"
    )

    print(
        "Confusion matrix  : "
        f"[[{metrics['true_negatives']}, "
        f"{metrics['false_positives']}], "
        f"[{metrics['false_negatives']}, "
        f"{metrics['true_positives']}]]"
    )


def binary_from_probability(
    probability: float,
) -> int:
    """
    Convert RoBERTa smishing probability to a binary prediction.

    IMPORTANT:
    This uses the conventional 0.50 decision boundary.

    The threshold is NOT optimized using the final test set.
    """

    return int(probability >= 0.50)


def binary_from_fusion_score(
    risk_score: float,
) -> int:
    """
    Convert the existing fusion risk score to binary classification.

    Existing SmishSentinel rule:
        >= 0.70 -> smishing
        < 0.70  -> not smishing
    """

    return int(
        risk_score >= SMISHING_THRESHOLD
    )


def load_roberta() -> tuple[Any, Any, torch.device]:
    """Load the frozen RoBERTa model and tokenizer."""

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"RoBERTa model directory not found:\n"
            f"{MODEL_PATH}"
        )

    print()
    print("Loading frozen RoBERTa model...")
    print(MODEL_PATH)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model.to(device)
    model.eval()

    print()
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


def run_roberta_inference(
    messages: list[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """
    Run frozen RoBERTa inference.

    Returns
    -------
    probabilities:
        Smishing probability for every message.

    predictions:
        Binary predictions using 0.50 threshold.
    """

    probabilities: list[float] = []
    predictions: list[int] = []

    total = len(messages)

    print()
    print("Running frozen RoBERTa inference...")
    print()

    start_time = time.perf_counter()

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

            batch_messages = messages[
                start:end
            ]

            encoded = tokenizer(
                batch_messages,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            outputs = model(
                **encoded
            )

            logits = outputs.logits

            probs = torch.softmax(
                logits,
                dim=-1,
            )

            # Class 1 = smishing
            batch_probabilities = (
                probs[:, 1]
                .detach()
                .cpu()
                .numpy()
                .tolist()
            )

            for probability in batch_probabilities:

                probability = float(
                    probability
                )

                probabilities.append(
                    probability
                )

                predictions.append(
                    binary_from_probability(
                        probability
                    )
                )

            processed = end

            if (
                processed % 500 == 0
                or processed == total
            ):

                print(
                    f"Processed "
                    f"{processed}/{total}"
                )

    runtime = (
        time.perf_counter()
        - start_time
    )

    print()
    print(
        f"RoBERTa inference runtime: "
        f"{runtime:.3f} seconds"
    )

    return (
        probabilities,
        predictions,
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)
    print(
        "SmishSentinel - "
        "Probability-Based Fusion Evaluation"
    )
    print(
        "Final Held-Out Test Set"
    )
    print("=" * 80)

    print()
    print("IMPORTANT:")
    print(
        "  - No model retraining"
    )
    print(
        "  - No test-set modification"
    )
    print(
        "  - No fusion-weight tuning"
    )
    print(
        "  - No threshold tuning"
    )
    print(
        "  - Existing detectors remain frozen"
    )

    # -----------------------------------------------------------------
    # LOAD TEST DATA
    # -----------------------------------------------------------------

    print()
    print("Loading final test set:")
    print(TEST_PATH)

    if not TEST_PATH.exists():

        raise FileNotFoundError(
            f"Final test set not found:\n"
            f"{TEST_PATH}"
        )

    df = pd.read_csv(
        TEST_PATH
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

    if not set(
        df["label"].unique()
    ).issubset({0, 1}):

        raise ValueError(
            "label must contain only 0 and 1."
        )

    print()
    print("TEST SET")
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
    # LOAD MODEL
    # -----------------------------------------------------------------

    tokenizer, model, device = (
        load_roberta()
    )

    # -----------------------------------------------------------------
    # ROberta PROBABILITIES
    # -----------------------------------------------------------------

    messages = (
        df["message"]
        .astype(str)
        .tolist()
    )

    (
        roberta_probabilities,
        roberta_predictions,
    ) = run_roberta_inference(
        messages,
        tokenizer,
        model,
        device,
    )

    if len(
        roberta_probabilities
    ) != len(df):

        raise RuntimeError(
            "RoBERTa probability count "
            "does not match test-set size."
        )

    # -----------------------------------------------------------------
    # STORE BASELINE PROBABILITIES
    # -----------------------------------------------------------------

    df["roberta_smishing_probability"] = (
        roberta_probabilities
    )

    df["roberta_probability_prediction"] = (
        roberta_predictions
    )

    # -----------------------------------------------------------------
    # BASELINE METRICS
    # -----------------------------------------------------------------

    y_true = (
        df["label"]
        .astype(int)
        .tolist()
    )

    roberta_metrics = calculate_metrics(
        y_true,
        roberta_predictions,
    )

    # -----------------------------------------------------------------
    # RUN CONTEXTUAL DETECTORS
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("RUNNING CONTEXTUAL DETECTORS")
    print("=" * 80)

    detailed_results: list[
        dict[str, Any]
    ] = []

    total = len(df)

    detector_start = (
        time.perf_counter()
    )

    for index, row in df.iterrows():

        message = str(
            row["message"]
        )

        # -------------------------------------------------------------
        # NORMALIZATION
        # -------------------------------------------------------------

        preprocessing_result = (
            normalize_message(
                message
            )
        )

        normalized_text = (
            preprocessing_result[
                "normalized_text"
            ]
        )

        # -------------------------------------------------------------
        # SOCIAL ENGINEERING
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

        # -------------------------------------------------------------
        # URL INTELLIGENCE
        # -------------------------------------------------------------

        detected_urls = list(
            preprocessing_result.get(
                "urls",
                [],
            )
        )

        reconstructed_urls = list(
            preprocessing_result.get(
                "reconstructed_urls",
                [],
            )
        )

        all_urls = list(
            dict.fromkeys(
                detected_urls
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

        # -------------------------------------------------------------
        # OBFUSCATION
        # -------------------------------------------------------------

        obfuscation_detected = bool(
            preprocessing_result.get(
                "obfuscation_detected",
                False,
            )
        )

        obfuscation_score = (
            1.0
            if obfuscation_detected
            else 0.0
        )

        # -------------------------------------------------------------
        # ACTUAL ROBERTA PROBABILITY
        # -------------------------------------------------------------

        text_score = float(
            roberta_probabilities[
                index
            ]
        )

        # -------------------------------------------------------------
        # EXISTING FUSION ENGINE
        # -------------------------------------------------------------

        fusion_result = fuse_risk(
            text_score=text_score,
            social_engineering_score=social_score,
            url_score=url_score,
            obfuscation_score=obfuscation_score,
        )

        fusion_score = safe_float(
            fusion_result.get(
                "risk_score",
                0.0,
            )
        )

        fusion_level = str(
            fusion_result.get(
                "risk_level",
                "safe",
            )
        )

        fusion_prediction = (
            binary_from_fusion_score(
                fusion_score
            )
        )

        roberta_prediction = (
            int(
                roberta_predictions[
                    index
                ]
            )
        )

        true_label = int(
            row["label"]
        )

        detailed_results.append(
            {
                "record_id": row[
                    "record_id"
                ],

                "message": message,

                "true_label": true_label,

                "roberta_smishing_probability":
                    round(
                        text_score,
                        8,
                    ),

                "roberta_prediction":
                    roberta_prediction,

                "social_engineering_score":
                    round(
                        social_score,
                        8,
                    ),

                "url_risk_score":
                    round(
                        url_score,
                        8,
                    ),

                "obfuscation_score":
                    round(
                        obfuscation_score,
                        8,
                    ),

                "fusion_risk_score":
                    round(
                        fusion_score,
                        8,
                    ),

                "fusion_risk_level":
                    fusion_level,

                "fusion_prediction":
                    fusion_prediction,

                "roberta_correct":
                    int(
                        roberta_prediction
                        == true_label
                    ),

                "fusion_correct":
                    int(
                        fusion_prediction
                        == true_label
                    ),

                "fusion_changed_decision":
                    int(
                        fusion_prediction
                        != roberta_prediction
                    ),
            }
        )

        if (
            (index + 1) % 500 == 0
            or index + 1 == total
        ):

            print(
                f"Processed contextual "
                f"analysis "
                f"{index + 1}/{total}"
            )

    detector_runtime = (
        time.perf_counter()
        - detector_start
    )

    print()
    print(
        f"Contextual detector runtime: "
        f"{detector_runtime:.3f} seconds"
    )

    results_df = pd.DataFrame(
        detailed_results
    )

    # -----------------------------------------------------------------
    # FUSION METRICS
    # -----------------------------------------------------------------

    fusion_predictions = (
        results_df[
            "fusion_prediction"
        ]
        .astype(int)
        .tolist()
    )

    fusion_metrics = calculate_metrics(
        y_true,
        fusion_predictions,
    )

    # -----------------------------------------------------------------
    # DECISION CHANGES
    # -----------------------------------------------------------------

    changed = results_df[
        results_df[
            "fusion_changed_decision"
        ] == 1
    ].copy()

    improved = changed[
        (
            changed[
                "fusion_correct"
            ] == 1
        )
        &
        (
            changed[
                "roberta_correct"
            ] == 0
        )
    ].copy()

    degraded = changed[
        (
            changed[
                "fusion_correct"
            ] == 0
        )
        &
        (
            changed[
                "roberta_correct"
            ] == 1
        )
    ].copy()

    unchanged_correct = results_df[
        (
            results_df[
                "fusion_changed_decision"
            ] == 0
        )
        &
        (
            results_df[
                "roberta_correct"
            ] == 1
        )
    ]

    unchanged_error = results_df[
        (
            results_df[
                "fusion_changed_decision"
            ] == 0
        )
        &
        (
            results_df[
                "roberta_correct"
            ] == 0
        )
    ]

    # -----------------------------------------------------------------
    # ERROR COUNTS
    # -----------------------------------------------------------------

    roberta_fp = (
        (
            results_df[
                "true_label"
            ] == 0
        )
        &
        (
            results_df[
                "roberta_prediction"
            ] == 1
        )
    )

    roberta_fn = (
        (
            results_df[
                "true_label"
            ] == 1
        )
        &
        (
            results_df[
                "roberta_prediction"
            ] == 0
        )
    )

    fusion_fp = (
        (
            results_df[
                "true_label"
            ] == 0
        )
        &
        (
            results_df[
                "fusion_prediction"
            ] == 1
        )
    )

    fusion_fn = (
        (
            results_df[
                "true_label"
            ] == 1
        )
        &
        (
            results_df[
                "fusion_prediction"
            ] == 0
        )
    )

    # -----------------------------------------------------------------
    # AUXILIARY SIGNALS
    # -----------------------------------------------------------------

    meaningful_social = (
        results_df[
            "social_engineering_score"
        ]
        >= 0.40
    )

    meaningful_url = (
        results_df[
            "url_risk_score"
        ]
        >= 0.40
    )

    obfuscated = (
        results_df[
            "obfuscation_score"
        ]
        > 0.0
    )

    # -----------------------------------------------------------------
    # PROBABILITY DISTRIBUTION
    # -----------------------------------------------------------------

    probability_series = (
        results_df[
            "roberta_smishing_probability"
        ]
    )

    probability_stats = {
        "minimum": float(
            probability_series.min()
        ),

        "maximum": float(
            probability_series.max()
        ),

        "mean": float(
            probability_series.mean()
        ),

        "median": float(
            probability_series.median()
        ),

        "std": float(
            probability_series.std()
        ),
    }

    # -----------------------------------------------------------------
    # UNCERTAIN ROBERTA CASES
    # -----------------------------------------------------------------

    uncertain_cases = results_df[
        (
            results_df[
                "roberta_smishing_probability"
            ] >= 0.20
        )
        &
        (
            results_df[
                "roberta_smishing_probability"
            ] <= 0.80
        )
    ].copy()

    # -----------------------------------------------------------------
    # PRINT RESULTS
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("PROBABILITY-BASED FUSION RESULTS")
    print("=" * 80)

    print_metrics(
        "BASELINE: RoBERTa Probability",
        roberta_metrics,
    )

    print_metrics(
        "COUNTERFACTUAL: "
        "RoBERTa Probability + Contextual Fusion",
        fusion_metrics,
    )

    # -----------------------------------------------------------------
    # COMPARISON
    # -----------------------------------------------------------------

    accuracy_delta = (
        fusion_metrics[
            "accuracy"
        ]
        -
        roberta_metrics[
            "accuracy"
        ]
    )

    precision_delta = (
        fusion_metrics[
            "precision"
        ]
        -
        roberta_metrics[
            "precision"
        ]
    )

    recall_delta = (
        fusion_metrics[
            "recall"
        ]
        -
        roberta_metrics[
            "recall"
        ]
    )

    f1_delta = (
        fusion_metrics[
            "f1"
        ]
        -
        roberta_metrics[
            "f1"
        ]
    )

    print()
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)

    print(
        f"Accuracy change  : "
        f"{accuracy_delta * 100:+.4f} "
        f"percentage points"
    )

    print(
        f"Precision change : "
        f"{precision_delta * 100:+.4f} "
        f"percentage points"
    )

    print(
        f"Recall change    : "
        f"{recall_delta * 100:+.4f} "
        f"percentage points"
    )

    print(
        f"F1 change        : "
        f"{f1_delta * 100:+.4f} "
        f"percentage points"
    )

    # -----------------------------------------------------------------
    # ERROR COUNTS
    # -----------------------------------------------------------------

    print()
    print("ERROR COUNTS")
    print("-" * 80)

    print(
        f"RoBERTa false positives : "
        f"{int(roberta_fp.sum())}"
    )

    print(
        f"Fusion false positives  : "
        f"{int(fusion_fp.sum())}"
    )

    print(
        f"RoBERTa false negatives : "
        f"{int(roberta_fn.sum())}"
    )

    print(
        f"Fusion false negatives  : "
        f"{int(fusion_fn.sum())}"
    )

    # -----------------------------------------------------------------
    # DECISION CHANGES
    # -----------------------------------------------------------------

    print()
    print("DECISION CHANGES")
    print("-" * 80)

    print(
        f"Changed decisions       : "
        f"{len(changed)}"
    )

    print(
        f"Improved decisions      : "
        f"{len(improved)}"
    )

    print(
        f"Degraded decisions      : "
        f"{len(degraded)}"
    )

    print(
        f"Unchanged + correct     : "
        f"{len(unchanged_correct)}"
    )

    print(
        f"Unchanged + error       : "
        f"{len(unchanged_error)}"
    )

    # -----------------------------------------------------------------
    # AUXILIARY SIGNAL COVERAGE
    # -----------------------------------------------------------------

    print()
    print("AUXILIARY SIGNAL COVERAGE")
    print("-" * 80)

    print(
        f"Meaningful social-engineering "
        f"signals : "
        f"{int(meaningful_social.sum())}"
    )

    print(
        f"Meaningful URL signals : "
        f"{int(meaningful_url.sum())}"
    )

    print(
        f"Obfuscation detected : "
        f"{int(obfuscated.sum())}"
    )

    # -----------------------------------------------------------------
    # PROBABILITY STATISTICS
    # -----------------------------------------------------------------

    print()
    print("ROBERTA PROBABILITY DISTRIBUTION")
    print("-" * 80)

    print(
        f"Minimum : "
        f"{probability_stats['minimum']:.6f}"
    )

    print(
        f"Maximum : "
        f"{probability_stats['maximum']:.6f}"
    )

    print(
        f"Mean    : "
        f"{probability_stats['mean']:.6f}"
    )

    print(
        f"Median  : "
        f"{probability_stats['median']:.6f}"
    )

    print(
        f"Std Dev : "
        f"{probability_stats['std']:.6f}"
    )

    print()
    print(
        f"Uncertain RoBERTa cases "
        f"(0.20-0.80): "
        f"{len(uncertain_cases)}"
    )

    # -----------------------------------------------------------------
    # FUSION RISK LEVEL DISTRIBUTION
    # -----------------------------------------------------------------

    print()
    print("FUSION RISK LEVEL DISTRIBUTION")
    print("-" * 80)

    level_counts = (
        results_df[
            "fusion_risk_level"
        ]
        .value_counts()
        .to_dict()
    )

    for level in [
        "safe",
        "suspicious",
        "smishing",
    ]:

        print(
            f"{level:<15}: "
            f"{int(level_counts.get(level, 0))}"
        )

    # -----------------------------------------------------------------
    # IMPROVED CASES
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("IMPROVED CASES")
    print("=" * 80)

    if len(improved) == 0:

        print(
            "No decisions were improved."
        )

    else:

        print(
            f"Total improved decisions: "
            f"{len(improved)}"
        )

        for _, row in (
            improved
            .head(20)
            .iterrows()
        ):

            print()
            print(
                f"Record ID: "
                f"{row['record_id']}"
            )

            print(
                f"True label: "
                f"{row['true_label']}"
            )

            print(
                f"Message: "
                f"{row['message']}"
            )

            print(
                f"RoBERTa probability: "
                f"{row['roberta_smishing_probability']:.6f}"
            )

            print(
                f"Social score: "
                f"{row['social_engineering_score']:.6f}"
            )

            print(
                f"URL score: "
                f"{row['url_risk_score']:.6f}"
            )

            print(
                f"Obfuscation score: "
                f"{row['obfuscation_score']:.6f}"
            )

            print(
                f"Fusion score: "
                f"{row['fusion_risk_score']:.6f}"
            )

            print(
                f"Fusion level: "
                f"{row['fusion_risk_level']}"
            )

    # -----------------------------------------------------------------
    # DEGRADED CASES
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("DEGRADED CASES")
    print("=" * 80)

    if len(degraded) == 0:

        print(
            "No decisions were degraded."
        )

    else:

        print(
            f"Total degraded decisions: "
            f"{len(degraded)}"
        )

        for _, row in (
            degraded
            .head(20)
            .iterrows()
        ):

            print()
            print(
                f"Record ID: "
                f"{row['record_id']}"
            )

            print(
                f"True label: "
                f"{row['true_label']}"
            )

            print(
                f"Message: "
                f"{row['message']}"
            )

            print(
                f"RoBERTa probability: "
                f"{row['roberta_smishing_probability']:.6f}"
            )

            print(
                f"Social score: "
                f"{row['social_engineering_score']:.6f}"
            )

            print(
                f"URL score: "
                f"{row['url_risk_score']:.6f}"
            )

            print(
                f"Obfuscation score: "
                f"{row['obfuscation_score']:.6f}"
            )

            print(
                f"Fusion score: "
                f"{row['fusion_risk_score']:.6f}"
            )

            print(
                f"Fusion level: "
                f"{row['fusion_risk_level']}"
            )

    # -----------------------------------------------------------------
    # SAVE DETAILED RESULTS
    # -----------------------------------------------------------------

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE SUMMARY JSON
    # -----------------------------------------------------------------

    summary = {

        "experiment":
            "Probability-based counterfactual fusion",

        "methodology": {
            "model":
                "Frozen RoBERTa",

            "max_length":
                MAX_LENGTH,

            "batch_size":
                BATCH_SIZE,

            "fusion_components": [
                "RoBERTa smishing probability",
                "Social-engineering detector",
                "URL intelligence",
                "Obfuscation detection",
                "Existing risk-fusion engine",
            ],

            "smishing_threshold":
                SMISHING_THRESHOLD,

            "suspicious_threshold":
                SUSPICIOUS_THRESHOLD,

            "test_set_tuning":
                False,

            "model_retraining":
                False,
        },

        "test_set": {
            "total_messages":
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

        "baseline_roberta": {
            "metrics":
                roberta_metrics,

            "probability_statistics":
                probability_stats,
        },

        "counterfactual_fusion": {
            "metrics":
                fusion_metrics,
        },

        "metric_delta": {
            "accuracy":
                accuracy_delta,

            "precision":
                precision_delta,

            "recall":
                recall_delta,

            "f1":
                f1_delta,
        },

        "decision_changes": {
            "changed":
                int(len(changed)),

            "improved":
                int(len(improved)),

            "degraded":
                int(len(degraded)),

            "unchanged_correct":
                int(
                    len(
                        unchanged_correct
                    )
                ),

            "unchanged_error":
                int(
                    len(
                        unchanged_error
                    )
                ),
        },

        "error_counts": {
            "roberta_false_positives":
                int(
                    roberta_fp.sum()
                ),

            "fusion_false_positives":
                int(
                    fusion_fp.sum()
                ),

            "roberta_false_negatives":
                int(
                    roberta_fn.sum()
                ),

            "fusion_false_negatives":
                int(
                    fusion_fn.sum()
                ),
        },

        "auxiliary_signal_coverage": {
            "meaningful_social_engineering":
                int(
                    meaningful_social.sum()
                ),

            "meaningful_url":
                int(
                    meaningful_url.sum()
                ),

            "obfuscation_detected":
                int(
                    obfuscated.sum()
                ),
        },

        "runtime": {
            "roberta_inference_seconds":
                None,

            "contextual_analysis_seconds":
                detector_runtime,
        },

        "improved_cases":
            improved[
                [
                    "record_id",
                    "true_label",
                    "message",
                    "roberta_smishing_probability",
                    "social_engineering_score",
                    "url_risk_score",
                    "obfuscation_score",
                    "fusion_risk_score",
                    "fusion_risk_level",
                ]
            ].to_dict(
                orient="records"
            ),

        "degraded_cases":
            degraded[
                [
                    "record_id",
                    "true_label",
                    "message",
                    "roberta_smishing_probability",
                    "social_engineering_score",
                    "url_risk_score",
                    "obfuscation_score",
                    "fusion_risk_score",
                    "fusion_risk_level",
                ]
            ].to_dict(
                orient="records"
            ),
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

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
        "Saved detailed predictions:"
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
        "Probability-based fusion "
        "evaluation completed."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()