"""
SmishSentinel - Counterfactual Fusion Evaluation

Purpose
-------
Evaluate whether combining the frozen RoBERTa text detector with:

    1. Social-engineering analysis
    2. URL intelligence
    3. Obfuscation detection
    4. Existing risk-fusion engine

can improve the final held-out test-set decision.

IMPORTANT
---------
- Does NOT retrain any model.
- Does NOT modify the final test set.
- Does NOT modify RoBERTa predictions.
- Does NOT modify the fusion engine.
- Does NOT tune thresholds using the test set.
- This is a counterfactual evaluation only.

Comparison
----------
Baseline:
    RoBERTa prediction

Counterfactual:
    RoBERTa probability
        +
    Social-engineering score
        +
    URL risk score
        +
    Obfuscation score
        ↓
    Existing risk fusion engine
        ↓
    SAFE / SUSPICIOUS / SMISHING

The experiment evaluates whether the existing multi-layer architecture
provides additional classification value.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

# ---------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------
# SmishSentinel components
# ---------------------------------------------------------------------

from app.preprocessing.normalizer import normalize_message
from app.detectors.social_engineering import analyze_social_engineering
from app.detectors.url_detector import analyze_urls
from app.fusion.risk_engine import fuse_risk


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

PREDICTIONS_PATH = (
    ROOT
    / "results"
    / "metrics"
    / "final_test_predictions.csv"
)

OUTPUT_CSV = (
    ROOT
    / "results"
    / "metrics"
    / "counterfactual_fusion_predictions.csv"
)

OUTPUT_JSON = (
    ROOT
    / "results"
    / "metrics"
    / "counterfactual_fusion_summary.json"
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# This is NOT a newly optimized threshold.
# It follows the existing risk engine's documented verdict boundary.
SMISHING_THRESHOLD = 0.70

# Existing risk engine thresholds:
# >= 0.70 -> smishing
# >= 0.40 -> suspicious
# < 0.40  -> safe
SUSPICIOUS_THRESHOLD = 0.40


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def safe_float(value: Any) -> float:
    """Convert a value to float safely."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def binary_roberta_prediction(row: pd.Series) -> int:
    """
    Convert the frozen RoBERTa prediction into binary labels.

    Expected values:
        smishing -> 1
        legitimate -> 0
    """
    prediction = str(row["roberta_prediction"]).strip().lower()

    if prediction in {"smishing", "spam", "1"}:
        return 1

    if prediction in {"legitimate", "ham", "safe", "0"}:
        return 0

    raise ValueError(
        f"Unexpected RoBERTa prediction: {row['roberta_prediction']!r}"
    )


def fusion_binary_prediction(risk_score: float) -> int:
    """
    Convert the existing fusion risk score to a binary decision.

    >= 0.70 -> smishing
    < 0.70  -> not smishing

    Suspicious messages therefore remain non-smishing for this
    binary classification comparison.
    """
    return int(risk_score >= SMISHING_THRESHOLD)


def calculate_metrics(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    """Calculate standard binary classification metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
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
        "total_errors": int(fp + fn),
    }


def print_metrics(
    name: str,
    metrics: dict[str, Any],
) -> None:
    """Print metrics in a readable format."""

    print()
    print(name)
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


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)
    print("SmishSentinel - Counterfactual Fusion Evaluation")
    print("Final Held-Out Test Set")
    print("=" * 80)

    print()
    print("IMPORTANT:")
    print("  - No model retraining")
    print("  - No test-set modification")
    print("  - No threshold tuning")
    print("  - Existing detectors remain frozen")
    print()

    # -----------------------------------------------------------------
    # Load predictions
    # -----------------------------------------------------------------

    print("Loading:")
    print(PREDICTIONS_PATH)

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Predictions file not found:\n{PREDICTIONS_PATH}"
        )

    df = pd.read_csv(PREDICTIONS_PATH)

    print()
    print(f"Loaded messages: {len(df)}")

    required_columns = {
        "record_id",
        "message",
        "true_label",
        "roberta_prediction",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(sorted(missing))
        )

    # -----------------------------------------------------------------
    # Validate test-set labels
    # -----------------------------------------------------------------

    df["true_label"] = df["true_label"].astype(int)

    if not set(df["true_label"].unique()).issubset({0, 1}):
        raise ValueError(
            "true_label must contain only 0 and 1."
        )

    print()
    print("TEST SET")
    print("-" * 80)
    print(f"Total messages : {len(df)}")
    print(
        f"Legitimate     : "
        f"{int((df['true_label'] == 0).sum())}"
    )
    print(
        f"Smishing       : "
        f"{int((df['true_label'] == 1).sum())}"
    )

    # -----------------------------------------------------------------
    # Frozen RoBERTa baseline
    # -----------------------------------------------------------------

    df["roberta_binary"] = df.apply(
        binary_roberta_prediction,
        axis=1,
    )

    y_true = df["true_label"].tolist()
    roberta_pred = df["roberta_binary"].tolist()

    roberta_metrics = calculate_metrics(
        y_true,
        roberta_pred,
    )

    # -----------------------------------------------------------------
    # Run contextual detectors
    # -----------------------------------------------------------------

    print()
    print("Running contextual detectors...")
    print()

    results: list[dict[str, Any]] = []

    total = len(df)

    for index, row in df.iterrows():

        message = str(row["message"])

        # -------------------------------------------------------------
        # Security-aware normalization
        # -------------------------------------------------------------

        preprocessing_result = normalize_message(message)

        normalized_text = preprocessing_result[
            "normalized_text"
        ]

        # -------------------------------------------------------------
        # Social-engineering detector
        # -------------------------------------------------------------

        social_result = analyze_social_engineering(
            normalized_text
        )

        social_score = safe_float(
            social_result.get("risk_score", 0.0)
        )

        # -------------------------------------------------------------
        # URL intelligence
        # -------------------------------------------------------------

        detected_urls = list(
            preprocessing_result.get("urls", [])
        )

        reconstructed_urls = list(
            preprocessing_result.get(
                "reconstructed_urls",
                [],
            )
        )

        all_urls = list(
            dict.fromkeys(
                detected_urls + reconstructed_urls
            )
        )

        url_result = analyze_urls(all_urls)

        url_score = safe_float(
            url_result.get("risk_score", 0.0)
        )

        # -------------------------------------------------------------
        # Obfuscation
        # -------------------------------------------------------------

        if preprocessing_result.get(
            "obfuscation_detected",
            False,
        ):
            obfuscation_score = 1.0
        else:
            obfuscation_score = 0.0

        # -------------------------------------------------------------
        # Frozen RoBERTa probability
        # -------------------------------------------------------------
        #
        # The predictions CSV contains the model prediction, but not
        # necessarily the probability.
        #
        # Therefore we use the binary prediction as the text-layer
        # signal for this counterfactual experiment:
        #
        #     smishing -> 1.0
        #     legitimate -> 0.0
        #
        # This is deliberately conservative and transparent.
        #
        # We do NOT reload or retrain RoBERTa here.
        # -------------------------------------------------------------

        roberta_text_score = float(
            row["roberta_binary"]
        )

        # -------------------------------------------------------------
        # Existing fusion engine
        # -------------------------------------------------------------

        fusion_result = fuse_risk(
            text_score=roberta_text_score,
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

        fusion_prediction = fusion_binary_prediction(
            fusion_score
        )

        # -------------------------------------------------------------
        # Store detailed result
        # -------------------------------------------------------------

        results.append(
            {
                "record_id": row["record_id"],
                "message": message,
                "true_label": int(row["true_label"]),

                "roberta_prediction": row[
                    "roberta_prediction"
                ],

                "roberta_binary": int(
                    row["roberta_binary"]
                ),

                "social_engineering_score": round(
                    social_score,
                    6,
                ),

                "url_risk_score": round(
                    url_score,
                    6,
                ),

                "obfuscation_score": round(
                    obfuscation_score,
                    6,
                ),

                "fusion_risk_score": round(
                    fusion_score,
                    6,
                ),

                "fusion_risk_level": fusion_level,

                "fusion_prediction": int(
                    fusion_prediction
                ),

                "roberta_correct": int(
                    row["roberta_binary"]
                    == row["true_label"]
                ),

                "fusion_correct": int(
                    fusion_prediction
                    == row["true_label"]
                ),

                "fusion_changed_decision": int(
                    fusion_prediction
                    != row["roberta_binary"]
                ),
            }
        )

        # Progress every 500 messages.
        if (index + 1) % 500 == 0 or index + 1 == total:
            print(
                f"Processed {index + 1}/{total}"
            )

    results_df = pd.DataFrame(results)

    # -----------------------------------------------------------------
    # Counterfactual fusion metrics
    # -----------------------------------------------------------------

    fusion_pred = results_df[
        "fusion_prediction"
    ].astype(int).tolist()

    fusion_metrics = calculate_metrics(
        y_true,
        fusion_pred,
    )

    # -----------------------------------------------------------------
    # Decision changes
    # -----------------------------------------------------------------

    changed = results_df[
        results_df["fusion_changed_decision"] == 1
    ].copy()

    improved = changed[
        (
            changed["fusion_correct"] == 1
        )
        & (
            changed["roberta_correct"] == 0
        )
    ]

    degraded = changed[
        (
            changed["fusion_correct"] == 0
        )
        & (
            changed["roberta_correct"] == 1
        )
    ]

    unchanged_correct = results_df[
        (
            results_df["fusion_changed_decision"] == 0
        )
        & (
            results_df["roberta_correct"] == 1
        )
    ]

    unchanged_error = results_df[
        (
            results_df["fusion_changed_decision"] == 0
        )
        & (
            results_df["roberta_correct"] == 0
        )
    ]

    # -----------------------------------------------------------------
    # FN / FP changes
    # -----------------------------------------------------------------

    roberta_fp = (
        (results_df["true_label"] == 0)
        & (results_df["roberta_binary"] == 1)
    )

    roberta_fn = (
        (results_df["true_label"] == 1)
        & (results_df["roberta_binary"] == 0)
    )

    fusion_fp = (
        (results_df["true_label"] == 0)
        & (results_df["fusion_prediction"] == 1)
    )

    fusion_fn = (
        (results_df["true_label"] == 1)
        & (results_df["fusion_prediction"] == 0)
    )

    # -----------------------------------------------------------------
    # Detector signal statistics
    # -----------------------------------------------------------------

    meaningful_social = (
        results_df["social_engineering_score"]
        >= 0.40
    )

    meaningful_url = (
        results_df["url_risk_score"]
        >= 0.40
    )

    obfuscated = (
        results_df["obfuscation_score"]
        > 0.0
    )

    # -----------------------------------------------------------------
    # Category analysis of changed decisions
    # -----------------------------------------------------------------

    changed_improvements = []

    for _, row in improved.iterrows():

        true_label = int(row["true_label"])

        if true_label == 1:
            change_type = "FN_to_TP"
        else:
            change_type = "FP_to_TN"

        changed_improvements.append(
            {
                "record_id": row["record_id"],
                "true_label": true_label,
                "message": row["message"],
                "change": change_type,
                "roberta_prediction": row[
                    "roberta_prediction"
                ],
                "social_engineering_score": row[
                    "social_engineering_score"
                ],
                "url_risk_score": row[
                    "url_risk_score"
                ],
                "obfuscation_score": row[
                    "obfuscation_score"
                ],
                "fusion_risk_score": row[
                    "fusion_risk_score"
                ],
                "fusion_risk_level": row[
                    "fusion_risk_level"
                ],
            }
        )

    # -----------------------------------------------------------------
    # Print results
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("COUNTERFACTUAL FUSION RESULTS")
    print("=" * 80)

    print_metrics(
        "BASELINE: RoBERTa",
        roberta_metrics,
    )

    print_metrics(
        "COUNTERFACTUAL: RoBERTa + Contextual Fusion",
        fusion_metrics,
    )

    print()
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)

    accuracy_delta = (
        fusion_metrics["accuracy"]
        - roberta_metrics["accuracy"]
    )

    precision_delta = (
        fusion_metrics["precision"]
        - roberta_metrics["precision"]
    )

    recall_delta = (
        fusion_metrics["recall"]
        - roberta_metrics["recall"]
    )

    f1_delta = (
        fusion_metrics["f1"]
        - roberta_metrics["f1"]
    )

    print(
        f"Accuracy change  : "
        f"{accuracy_delta * 100:+.4f} percentage points"
    )

    print(
        f"Precision change : "
        f"{precision_delta * 100:+.4f} percentage points"
    )

    print(
        f"Recall change    : "
        f"{recall_delta * 100:+.4f} percentage points"
    )

    print(
        f"F1 change        : "
        f"{f1_delta * 100:+.4f} percentage points"
    )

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

    print()
    print("AUXILIARY SIGNAL COVERAGE")
    print("-" * 80)

    print(
        f"Messages with meaningful "
        f"social-engineering signal : "
        f"{int(meaningful_social.sum())}"
    )

    print(
        f"Messages with meaningful "
        f"URL signal                : "
        f"{int(meaningful_url.sum())}"
    )

    print(
        f"Messages with obfuscation  : "
        f"{int(obfuscated.sum())}"
    )

    print()
    print("FUSION RISK LEVEL DISTRIBUTION")
    print("-" * 80)

    level_counts = (
        results_df["fusion_risk_level"]
        .value_counts()
        .to_dict()
    )

    for level in ["safe", "suspicious", "smishing"]:

        print(
            f"{level:<15}: "
            f"{int(level_counts.get(level, 0))}"
        )

    # -----------------------------------------------------------------
    # Improved cases
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("IMPROVED CASES")
    print("=" * 80)

    if len(improved) == 0:

        print("No decisions were improved.")

    else:

        print(
            f"Total improved decisions: "
            f"{len(improved)}"
        )

        for item in changed_improvements[:20]:

            print()
            print(
                f"Record ID: {item['record_id']}"
            )

            print(
                f"True label: {item['true_label']}"
            )

            print(
                f"Message: {item['message']}"
            )

            print(
                f"Social score: "
                f"{item['social_engineering_score']:.4f}"
            )

            print(
                f"URL score: "
                f"{item['url_risk_score']:.4f}"
            )

            print(
                f"Obfuscation: "
                f"{item['obfuscation_score']:.4f}"
            )

            print(
                f"Fusion score: "
                f"{item['fusion_risk_score']:.4f}"
            )

            print(
                f"Fusion level: "
                f"{item['fusion_risk_level']}"
            )

    # -----------------------------------------------------------------
    # Degraded cases
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("DEGRADED CASES")
    print("=" * 80)

    if len(degraded) == 0:

        print("No decisions were degraded.")

    else:

        print(
            f"Total degraded decisions: "
            f"{len(degraded)}"
        )

        for _, row in degraded.head(20).iterrows():

            print()
            print(
                f"Record ID: {row['record_id']}"
            )

            print(
                f"True label: {row['true_label']}"
            )

            print(
                f"Message: {row['message']}"
            )

            print(
                f"Social score: "
                f"{row['social_engineering_score']:.4f}"
            )

            print(
                f"URL score: "
                f"{row['url_risk_score']:.4f}"
            )

            print(
                f"Obfuscation: "
                f"{row['obfuscation_score']:.4f}"
            )

            print(
                f"Fusion score: "
                f"{row['fusion_risk_score']:.4f}"
            )

            print(
                f"Fusion level: "
                f"{row['fusion_risk_level']}"
            )

    # -----------------------------------------------------------------
    # Save detailed predictions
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
    # Build summary JSON
    # -----------------------------------------------------------------

    summary = {
        "experiment": (
            "Counterfactual fusion evaluation"
        ),

        "test_set": {
            "total_messages": int(len(df)),
            "legitimate": int(
                (df["true_label"] == 0).sum()
            ),
            "smishing": int(
                (df["true_label"] == 1).sum()
            ),
        },

        "baseline": {
            "model": "RoBERTa",
            "metrics": roberta_metrics,
        },

        "counterfactual_fusion": {
            "components": [
                "RoBERTa frozen prediction",
                "Social-engineering detector",
                "URL intelligence",
                "Obfuscation detection",
                "Existing risk-fusion engine",
            ],
            "smishing_threshold": SMISHING_THRESHOLD,
            "suspicious_threshold": SUSPICIOUS_THRESHOLD,
            "metrics": fusion_metrics,
        },

        "delta": {
            "accuracy": accuracy_delta,
            "precision": precision_delta,
            "recall": recall_delta,
            "f1": f1_delta,
        },

        "decision_changes": {
            "changed": int(len(changed)),
            "improved": int(len(improved)),
            "degraded": int(len(degraded)),
            "unchanged_correct": int(
                len(unchanged_correct)
            ),
            "unchanged_error": int(
                len(unchanged_error)
            ),
        },

        "error_counts": {
            "roberta_false_positives": int(
                roberta_fp.sum()
            ),
            "fusion_false_positives": int(
                fusion_fp.sum()
            ),
            "roberta_false_negatives": int(
                roberta_fn.sum()
            ),
            "fusion_false_negatives": int(
                fusion_fn.sum()
            ),
        },

        "auxiliary_signal_coverage": {
            "meaningful_social_engineering": int(
                meaningful_social.sum()
            ),
            "meaningful_url": int(
                meaningful_url.sum()
            ),
            "obfuscation_detected": int(
                obfuscated.sum()
            ),
        },

        "improved_cases": changed_improvements,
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
    # Final status
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print("Saved detailed predictions:")
    print(OUTPUT_CSV)

    print()
    print("Saved summary:")
    print(OUTPUT_JSON)

    print()
    print("=" * 80)
    print("Counterfactual fusion evaluation completed.")
    print("=" * 80)


if __name__ == "__main__":
    main()