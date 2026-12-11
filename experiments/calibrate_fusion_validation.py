"""
SmishSentinel - Validation-Set Fusion Calibration

Purpose
-------
Calibrate the Risk Fusion Engine using ONLY the locked validation set.

The final test set MUST NOT be used during this experiment.

This experiment evaluates:
    1. RoBERTa text probability
    2. Social-engineering signal
    3. URL intelligence
    4. Obfuscation signal

A predefined grid of fusion weights and decision thresholds is tested.

IMPORTANT
---------
- No model retraining.
- No modification of train/validation/test data.
- final_test.csv is NEVER loaded.
- Fusion parameters are selected using validation data only.
- The selected configuration is saved for subsequent freezing.
- The final test evaluation must be performed separately AFTER this
  configuration is frozen.

Research objective
------------------
Determine whether contextual signals can improve the primary
RoBERTa detector when the fusion parameters are calibrated on
development/validation data.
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
    f1_score,
    precision_score,
    recall_score,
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
    / "fusion_validation_calibration.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "fusion_validation_calibration.json"
)

OUTPUT_SELECTED = (
    OUTPUT_DIR
    / "selected_fusion_configuration.json"
)

OUTPUT_FEATURES = (
    OUTPUT_DIR
    / "validation_fusion_features.csv"
)


# ---------------------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------------------

MAX_LENGTH = 128
BATCH_SIZE = 16


# ---------------------------------------------------------------------
# DECISION THRESHOLDS TO EVALUATE
# ---------------------------------------------------------------------
#
# These are candidate thresholds for converting the fused risk score
# into a binary smishing/non-smishing decision.
#
# They are evaluated ONLY on validation data.
#
# The existing production/default threshold is 0.70.
# ---------------------------------------------------------------------

RISK_THRESHOLDS = [
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]


# ---------------------------------------------------------------------
# WEIGHT GRID
# ---------------------------------------------------------------------
#
# We deliberately use a compact, interpretable grid rather than
# arbitrary optimization.
#
# Text is always the dominant signal.
#
# The four weights must sum to 1.0.
# ---------------------------------------------------------------------

WEIGHT_CONFIGURATIONS = [
    {
        "name": "Baseline_Text_Dominant",
        "text": 0.60,
        "social": 0.20,
        "url": 0.15,
        "obfuscation": 0.05,
    },

    {
        "name": "Text_Heavy_Context",
        "text": 0.65,
        "social": 0.20,
        "url": 0.10,
        "obfuscation": 0.05,
    },

    {
        "name": "Text_Heavy_Obfuscation",
        "text": 0.65,
        "social": 0.15,
        "url": 0.10,
        "obfuscation": 0.10,
    },

    {
        "name": "Balanced_Context",
        "text": 0.55,
        "social": 0.25,
        "url": 0.15,
        "obfuscation": 0.05,
    },

    {
        "name": "Balanced_Obfuscation",
        "text": 0.55,
        "social": 0.20,
        "url": 0.15,
        "obfuscation": 0.10,
    },

    {
        "name": "Context_Heavy",
        "text": 0.50,
        "social": 0.30,
        "url": 0.15,
        "obfuscation": 0.05,
    },

    {
        "name": "Social_Heavy",
        "text": 0.55,
        "social": 0.30,
        "url": 0.10,
        "obfuscation": 0.05,
    },

    {
        "name": "URL_Heavy",
        "text": 0.55,
        "social": 0.20,
        "url": 0.20,
        "obfuscation": 0.05,
    },

    {
        "name": "Obfuscation_Heavy",
        "text": 0.55,
        "social": 0.20,
        "url": 0.10,
        "obfuscation": 0.15,
    },

    {
        "name": "Equal_Auxiliary",
        "text": 0.55,
        "social": 0.15,
        "url": 0.15,
        "obfuscation": 0.15,
    },

    {
        "name": "Strong_Context",
        "text": 0.50,
        "social": 0.35,
        "url": 0.10,
        "obfuscation": 0.05,
    },

    {
        "name": "Strong_Obfuscation",
        "text": 0.50,
        "social": 0.20,
        "url": 0.10,
        "obfuscation": 0.20,
    },
]


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def safe_float(value: Any) -> float:
    """Safely convert a value to float."""

    try:
        return float(value)

    except (TypeError, ValueError):
        return 0.0


def validate_weights(
    configuration: dict[str, Any],
) -> None:
    """Ensure fusion weights are valid."""

    weights = [
        float(configuration["text"]),
        float(configuration["social"]),
        float(configuration["url"]),
        float(configuration["obfuscation"]),
    ]

    total = sum(weights)

    if not np.isclose(
        total,
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            f"Invalid weight configuration "
            f"{configuration['name']}: "
            f"weights sum to {total}, "
            f"not 1.0."
        )

    if any(
        weight < 0.0
        for weight in weights
    ):
        raise ValueError(
            f"Negative weight found in "
            f"{configuration['name']}."
        )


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


def load_roberta():
    """Load the frozen RoBERTa model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"RoBERTa model not found:\n"
            f"{MODEL_PATH}"
        )

    print()
    print(
        "Loading frozen RoBERTa..."
    )

    print(
        f"Model path: {MODEL_PATH}"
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


def run_roberta(
    messages: list[str],
    tokenizer,
    model,
    device,
) -> tuple[list[float], float]:
    """Generate continuous RoBERTa smishing probabilities."""

    probabilities: list[float] = []

    total = len(messages)

    print()
    print(
        "Running frozen RoBERTa inference..."
    )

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
                for key, value in encoded.items()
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
        f"RoBERTa runtime: "
        f"{runtime:.3f} seconds"
    )

    return (
        probabilities,
        runtime,
    )


def calculate_fused_score(
    text_score: float,
    social_score: float,
    url_score: float,
    obfuscation_score: float,
    weights: dict[str, Any],
) -> float:
    """
    Calculate weighted fusion score.

    IMPORTANT:
    This calibration experiment intentionally uses a transparent
    weighted combination rather than modifying the existing
    production risk engine.

    The purpose is to determine whether a calibrated linear fusion
    configuration is useful before freezing it.
    """

    text_score = np.clip(
        text_score,
        0.0,
        1.0,
    )

    social_score = np.clip(
        social_score,
        0.0,
        1.0,
    )

    url_score = np.clip(
        url_score,
        0.0,
        1.0,
    )

    obfuscation_score = np.clip(
        obfuscation_score,
        0.0,
        1.0,
    )

    score = (
        weights["text"]
        * text_score
        +
        weights["social"]
        * social_score
        +
        weights["url"]
        * url_score
        +
        weights["obfuscation"]
        * obfuscation_score
    )

    return float(
        np.clip(
            score,
            0.0,
            1.0,
        )
    )


def evaluate_configuration(
    y_true: list[int],
    text_scores: list[float],
    social_scores: list[float],
    url_scores: list[float],
    obfuscation_scores: list[float],
    weights: dict[str, Any],
    threshold: float,
) -> tuple[dict[str, Any], list[float], list[int]]:
    """Evaluate one fusion configuration."""

    risk_scores: list[float] = []
    predictions: list[int] = []

    for index in range(
        len(y_true)
    ):

        risk_score = (
            calculate_fused_score(
                text_score=
                    text_scores[index],

                social_score=
                    social_scores[index],

                url_score=
                    url_scores[index],

                obfuscation_score=
                    obfuscation_scores[index],

                weights=weights,
            )
        )

        prediction = int(
            risk_score >= threshold
        )

        risk_scores.append(
            risk_score
        )

        predictions.append(
            prediction
        )

    metrics = calculate_metrics(
        y_true,
        predictions,
    )

    return (
        metrics,
        risk_scores,
        predictions,
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)
    print(
        "SmishSentinel - Validation Fusion Calibration"
    )
    print("=" * 80)

    print()
    print(
        "FINAL TEST SET IS LOCKED."
    )

    print(
        "This script will NOT load final_test.csv."
    )

    print()
    print(
        "Calibration data:"
    )

    print(
        VALIDATION_PATH
    )

    # -----------------------------------------------------------------
    # SAFETY CHECK
    # -----------------------------------------------------------------

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation set not found:\n"
            f"{VALIDATION_PATH}"
        )

    # Explicitly ensure this script is not accidentally pointed at test.

    if (
        "final_test"
        in str(VALIDATION_PATH).lower()
    ):
        raise RuntimeError(
            "SAFETY CHECK FAILED: "
            "validation path contains "
            "'final_test'."
        )

    # -----------------------------------------------------------------
    # VALIDATE WEIGHT CONFIGURATIONS
    # -----------------------------------------------------------------

    for configuration in (
        WEIGHT_CONFIGURATIONS
    ):
        validate_weights(
            configuration
        )

    # -----------------------------------------------------------------
    # LOAD VALIDATION DATA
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
    # LOAD MODEL
    # -----------------------------------------------------------------

    (
        tokenizer,
        model,
        device,
    ) = load_roberta()

    messages = (
        df["message"]
        .astype(str)
        .tolist()
    )

    y_true = (
        df["label"]
        .astype(int)
        .tolist()
    )

    # -----------------------------------------------------------------
    # ROBERTA PROBABILITIES
    # -----------------------------------------------------------------

    (
        roberta_probabilities,
        roberta_runtime,
    ) = run_roberta(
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
            "does not match validation-set size."
        )

    # -----------------------------------------------------------------
    # AUXILIARY DETECTORS
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "RUNNING AUXILIARY DETECTORS"
    )
    print("=" * 80)

    social_scores: list[float] = []
    url_scores: list[float] = []
    obfuscation_scores: list[float] = []

    start_time = (
        time.perf_counter()
    )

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

        # -------------------------------------------------------------
        # URL intelligence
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

        url_result = (
            analyze_urls(
                all_urls
            )
        )

        url_score = safe_float(
            url_result.get(
                "risk_score",
                0.0,
            )
        )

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

        if (
            (index + 1) % 500 == 0
            or index + 1 == len(messages)
        ):
            print(
                f"Processed "
                f"{index + 1}/"
                f"{len(messages)}"
            )

    auxiliary_runtime = (
        time.perf_counter()
        - start_time
    )

    print()
    print(
        f"Auxiliary detector runtime: "
        f"{auxiliary_runtime:.3f} seconds"
    )

    # -----------------------------------------------------------------
    # SAVE VALIDATION FEATURES
    # -----------------------------------------------------------------
    #
    # This file records the frozen detector outputs used for calibration.
    # It contains validation data only.
    # -----------------------------------------------------------------

    feature_df = pd.DataFrame(
        {
            "record_id":
                df["record_id"].tolist(),

            "true_label":
                y_true,

            "roberta_probability":
                roberta_probabilities,

            "social_engineering_score":
                social_scores,

            "url_risk_score":
                url_scores,

            "obfuscation_score":
                obfuscation_scores,
        }
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    feature_df.to_csv(
        OUTPUT_FEATURES,
        index=False,
    )

    # -----------------------------------------------------------------
    # SIGNAL COVERAGE
    # -----------------------------------------------------------------

    meaningful_social = sum(
        score >= 0.40
        for score in social_scores
    )

    meaningful_url = sum(
        score >= 0.40
        for score in url_scores
    )

    obfuscation_count = sum(
        score > 0.0
        for score in obfuscation_scores
    )

    print()
    print(
        "VALIDATION SIGNAL COVERAGE"
    )

    print("-" * 80)

    print(
        f"Meaningful social-engineering "
        f"signals : {meaningful_social}"
    )

    print(
        f"Meaningful URL signals : "
        f"{meaningful_url}"
    )

    print(
        f"Obfuscation detected : "
        f"{obfuscation_count}"
    )

    # -----------------------------------------------------------------
    # BASELINE ROBERTA
    # -----------------------------------------------------------------

    baseline_predictions = [
        int(
            score >= 0.50
        )
        for score
        in roberta_probabilities
    ]

    baseline_metrics = calculate_metrics(
        y_true,
        baseline_predictions,
    )

    # -----------------------------------------------------------------
    # CALIBRATION
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "RUNNING VALIDATION CALIBRATION"
    )
    print("=" * 80)

    print()
    print(
        f"Weight configurations : "
        f"{len(WEIGHT_CONFIGURATIONS)}"
    )

    print(
        f"Thresholds            : "
        f"{len(RISK_THRESHOLDS)}"
    )

    print(
        f"Total configurations  : "
        f"{len(WEIGHT_CONFIGURATIONS) * len(RISK_THRESHOLDS)}"
    )

    results: list[dict[str, Any]] = []

    for weight_configuration in (
        WEIGHT_CONFIGURATIONS
    ):

        for threshold in (
            RISK_THRESHOLDS
        ):

            (
                metrics,
                risk_scores,
                predictions,
            ) = evaluate_configuration(
                y_true=
                    y_true,

                text_scores=
                    roberta_probabilities,

                social_scores=
                    social_scores,

                url_scores=
                    url_scores,

                obfuscation_scores=
                    obfuscation_scores,

                weights=
                    weight_configuration,

                threshold=
                    threshold,
            )

            result = {
                "configuration":
                    weight_configuration["name"],

                "text_weight":
                    weight_configuration["text"],

                "social_weight":
                    weight_configuration["social"],

                "url_weight":
                    weight_configuration["url"],

                "obfuscation_weight":
                    weight_configuration["obfuscation"],

                "threshold":
                    threshold,

                **metrics,
            }

            results.append(
                result
            )

    results_df = pd.DataFrame(
        results
    )

    # -----------------------------------------------------------------
    # BASELINE COMPARISON
    # -----------------------------------------------------------------

    results_df[
        "accuracy_delta_pp"
    ] = (
        results_df["accuracy"]
        - baseline_metrics["accuracy"]
    ) * 100

    results_df[
        "precision_delta_pp"
    ] = (
        results_df["precision"]
        - baseline_metrics["precision"]
    ) * 100

    results_df[
        "recall_delta_pp"
    ] = (
        results_df["recall"]
        - baseline_metrics["recall"]
    ) * 100

    results_df[
        "f1_delta_pp"
    ] = (
        results_df["f1"]
        - baseline_metrics["f1"]
    ) * 100

    results_df[
        "error_delta"
    ] = (
        results_df["total_errors"]
        - baseline_metrics["total_errors"]
    )

    # -----------------------------------------------------------------
    # SELECT BEST CONFIGURATION
    # -----------------------------------------------------------------
    #
    # Primary criterion:
    #     F1
    #
    # Tie breakers:
    #     1. Recall
    #     2. Precision
    #     3. Accuracy
    #     4. Lower total errors
    #
    # This avoids selecting a configuration based solely on accuracy
    # in the imbalanced validation set.
    # -----------------------------------------------------------------

    ranked_df = (
        results_df
        .sort_values(
            by=[
                "f1",
                "recall",
                "precision",
                "accuracy",
                "total_errors",
            ],
            ascending=[
                False,
                False,
                False,
                False,
                True,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    best = ranked_df.iloc[0]

    # -----------------------------------------------------------------
    # BEST RESULTS BY CONFIGURATION
    # -----------------------------------------------------------------

    best_by_configuration = (
        ranked_df
        .groupby(
            "configuration",
            as_index=False,
        )
        .first()
        .sort_values(
            by=[
                "f1",
                "recall",
                "precision",
            ],
            ascending=False,
        )
    )

    # -----------------------------------------------------------------
    # DECISION CHANGE ANALYSIS
    # ---------------------------------------------------------------------

    selected_weight_name = str(
        best["configuration"]
    )

    selected_threshold = float(
        best["threshold"]
    )

    selected_weights = {
        "name":
            selected_weight_name,

        "text":
            float(best["text_weight"]),

        "social":
            float(best["social_weight"]),

        "url":
            float(best["url_weight"]),

        "obfuscation":
            float(
                best[
                    "obfuscation_weight"
                ]
            ),
    }

    (
        selected_metrics,
        selected_risk_scores,
        selected_predictions,
    ) = evaluate_configuration(
        y_true=
            y_true,

        text_scores=
            roberta_probabilities,

        social_scores=
            social_scores,

        url_scores=
            url_scores,

        obfuscation_scores=
            obfuscation_scores,

        weights=
            selected_weights,

        threshold=
            selected_threshold,
    )

    changed = 0
    improved = 0
    degraded = 0

    changed_records = []

    for index in range(
        len(y_true)
    ):

        baseline_prediction = (
            baseline_predictions[index]
        )

        selected_prediction = (
            selected_predictions[index]
        )

        true_label = (
            y_true[index]
        )

        if (
            baseline_prediction
            != selected_prediction
        ):

            changed += 1

            baseline_correct = (
                baseline_prediction
                == true_label
            )

            selected_correct = (
                selected_prediction
                == true_label
            )

            if (
                not baseline_correct
                and selected_correct
            ):

                improved += 1
                change_type = (
                    "improved"
                )

            elif (
                baseline_correct
                and not selected_correct
            ):

                degraded += 1
                change_type = (
                    "degraded"
                )

            else:

                change_type = (
                    "changed"
                )

            changed_records.append(
                {
                    "record_id":
                        df.iloc[index][
                            "record_id"
                        ],

                    "true_label":
                        true_label,

                    "message":
                        messages[index],

                    "roberta_probability":
                        roberta_probabilities[
                            index
                        ],

                    "social_engineering_score":
                        social_scores[index],

                    "url_risk_score":
                        url_scores[index],

                    "obfuscation_score":
                        obfuscation_scores[index],

                    "baseline_prediction":
                        baseline_prediction,

                    "selected_prediction":
                        selected_prediction,

                    "selected_risk_score":
                        selected_risk_scores[
                            index
                        ],

                    "change":
                        change_type,
                }
            )

    # -----------------------------------------------------------------
    # PRINT SUMMARY
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "VALIDATION CALIBRATION RESULTS"
    )
    print("=" * 80)

    print()
    print(
        "ROBERTA BASELINE"
    )

    print("-" * 80)

    print(
        f"Accuracy          : "
        f"{baseline_metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Precision         : "
        f"{baseline_metrics['precision'] * 100:.4f}%"
    )

    print(
        f"Recall            : "
        f"{baseline_metrics['recall'] * 100:.4f}%"
    )

    print(
        f"F1 Score          : "
        f"{baseline_metrics['f1'] * 100:.4f}%"
    )

    print(
        f"False positives   : "
        f"{baseline_metrics['false_positives']}"
    )

    print(
        f"False negatives   : "
        f"{baseline_metrics['false_negatives']}"
    )

    print(
        f"Total errors      : "
        f"{baseline_metrics['total_errors']}"
    )

    print()
    print(
        "SELECTED VALIDATION CONFIGURATION"
    )

    print("-" * 80)

    print(
        f"Configuration     : "
        f"{selected_weight_name}"
    )

    print(
        f"Text weight       : "
        f"{selected_weights['text']:.2f}"
    )

    print(
        f"Social weight     : "
        f"{selected_weights['social']:.2f}"
    )

    print(
        f"URL weight        : "
        f"{selected_weights['url']:.2f}"
    )

    print(
        f"Obfuscation weight: "
        f"{selected_weights['obfuscation']:.2f}"
    )

    print(
        f"Risk threshold    : "
        f"{selected_threshold:.2f}"
    )

    print()
    print(
        "CALIBRATED PERFORMANCE"
    )

    print("-" * 80)

    print(
        f"Accuracy          : "
        f"{selected_metrics['accuracy'] * 100:.4f}%"
    )

    print(
        f"Precision         : "
        f"{selected_metrics['precision'] * 100:.4f}%"
    )

    print(
        f"Recall            : "
        f"{selected_metrics['recall'] * 100:.4f}%"
    )

    print(
        f"F1 Score          : "
        f"{selected_metrics['f1'] * 100:.4f}%"
    )

    print(
        f"False positives   : "
        f"{selected_metrics['false_positives']}"
    )

    print(
        f"False negatives   : "
        f"{selected_metrics['false_negatives']}"
    )

    print(
        f"Total errors      : "
        f"{selected_metrics['total_errors']}"
    )

    print()
    print(
        "CHANGE VS ROBERTA"
    )

    print("-" * 80)

    print(
        f"Accuracy change   : "
        f"{(selected_metrics['accuracy'] - baseline_metrics['accuracy']) * 100:+.4f} pp"
    )

    print(
        f"Precision change  : "
        f"{(selected_metrics['precision'] - baseline_metrics['precision']) * 100:+.4f} pp"
    )

    print(
        f"Recall change     : "
        f"{(selected_metrics['recall'] - baseline_metrics['recall']) * 100:+.4f} pp"
    )

    print(
        f"F1 change         : "
        f"{(selected_metrics['f1'] - baseline_metrics['f1']) * 100:+.4f} pp"
    )

    print(
        f"Error change      : "
        f"{selected_metrics['total_errors'] - baseline_metrics['total_errors']:+d}"
    )

    print()
    print(
        "DECISION CHANGES"
    )

    print("-" * 80)

    print(
        f"Changed           : "
        f"{changed}"
    )

    print(
        f"Improved          : "
        f"{improved}"
    )

    print(
        f"Degraded          : "
        f"{degraded}"
    )

    print()
    print(
        "TOP 10 VALIDATION CONFIGURATIONS"
    )

    print("-" * 120)

    print(
        f"{'Rank':<6}"
        f"{'Configuration':<28}"
        f"{'Threshold':>10}"
        f"{'Accuracy':>11}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'F1':>11}"
        f"{'Errors':>9}"
    )

    print("-" * 120)

    for rank, (_, row) in enumerate(
        ranked_df.head(10).iterrows(),
        start=1,
    ):

        print(
            f"{rank:<6}"
            f"{str(row['configuration']):<28}"
            f"{row['threshold']:>10.2f}"
            f"{row['accuracy'] * 100:>10.4f}%"
            f"{row['precision'] * 100:>10.4f}%"
            f"{row['recall'] * 100:>10.4f}%"
            f"{row['f1'] * 100:>10.4f}%"
            f"{int(row['total_errors']):>9}"
        )

    # -----------------------------------------------------------------
    # SAVE ALL CALIBRATION RESULTS
    # -----------------------------------------------------------------

    results_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE SELECTED CONFIGURATION
    # -----------------------------------------------------------------

    selected_configuration = {
        "experiment":
            "SmishSentinel validation fusion calibration",

        "selection_method": {
            "primary_metric":
                "F1",

            "tie_breakers": [
                "recall",
                "precision",
                "accuracy",
                "lower_total_errors",
            ],
        },

        "validation_set": {
            "path":
                str(VALIDATION_PATH),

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

        "selected_configuration": {
            "name":
                selected_weight_name,

            "text_weight":
                selected_weights["text"],

            "social_weight":
                selected_weights["social"],

            "url_weight":
                selected_weights["url"],

            "obfuscation_weight":
                selected_weights[
                    "obfuscation"
                ],

            "risk_threshold":
                selected_threshold,
        },

        "validation_metrics": {
            key:
                value
            for key, value
            in selected_metrics.items()
        },

        "baseline_roberta_metrics": {
            key:
                value
            for key, value
            in baseline_metrics.items()
        },

        "delta_vs_baseline": {
            "accuracy_pp":
                (
                    selected_metrics["accuracy"]
                    - baseline_metrics["accuracy"]
                ) * 100,

            "precision_pp":
                (
                    selected_metrics["precision"]
                    - baseline_metrics["precision"]
                ) * 100,

            "recall_pp":
                (
                    selected_metrics["recall"]
                    - baseline_metrics["recall"]
                ) * 100,

            "f1_pp":
                (
                    selected_metrics["f1"]
                    - baseline_metrics["f1"]
                ) * 100,

            "error_count":
                (
                    selected_metrics["total_errors"]
                    - baseline_metrics["total_errors"]
                ),
        },

        "decision_changes": {
            "changed":
                changed,

            "improved":
                improved,

            "degraded":
                degraded,
        },

        "signal_coverage": {
            "meaningful_social_engineering":
                meaningful_social,

            "meaningful_url":
                meaningful_url,

            "obfuscation_detected":
                obfuscation_count,
        },

        "runtime_seconds": {
            "roberta":
                roberta_runtime,

            "auxiliary_detectors":
                auxiliary_runtime,
        },

        "test_set_used":
            False,

        "test_set_path":
            str(
                ROOT
                / "datasets"
                / "processed"
                / "final_test.csv"
            ),

        "configuration_status":
            "SELECTED_FOR_FINAL_TEST_EVALUATION",
    }

    with open(
        OUTPUT_SELECTED,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selected_configuration,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------------------
    # SAVE COMPLETE JSON
    # -----------------------------------------------------------------

    calibration_summary = {
        "experiment":
            "SmishSentinel validation fusion calibration",

        "methodology": {
            "validation_only":
                True,

            "test_set_used":
                False,

            "model_retraining":
                False,

            "test_set_tuning":
                False,

            "weight_grid_size":
                len(
                    WEIGHT_CONFIGURATIONS
                ),

            "threshold_grid_size":
                len(
                    RISK_THRESHOLDS
                ),

            "total_evaluated_configurations":
                len(results_df),

            "selection_primary_metric":
                "F1",

            "selection_tie_breakers": [
                "recall",
                "precision",
                "accuracy",
                "lower_total_errors",
            ],
        },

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

        "baseline_roberta":
            baseline_metrics,

        "selected_configuration":
            selected_configuration[
                "selected_configuration"
            ],

        "selected_validation_metrics":
            selected_metrics,

        "delta_vs_baseline":
            selected_configuration[
                "delta_vs_baseline"
            ],

        "decision_changes":
            selected_configuration[
                "decision_changes"
            ],

        "signal_coverage":
            selected_configuration[
                "signal_coverage"
            ],

        "top_10_configurations":
            ranked_df.head(10).to_dict(
                orient="records"
            ),

        "best_by_weight_configuration":
            best_by_configuration.to_dict(
                orient="records"
            ),

        "runtime_seconds":
            selected_configuration[
                "runtime_seconds"
            ],

        "output_files": {
            "all_calibration_results":
                str(OUTPUT_CSV),

            "selected_configuration":
                str(OUTPUT_SELECTED),

            "validation_features":
                str(OUTPUT_FEATURES),
        },

        "configuration_status":
            "SELECTED_FOR_FINAL_TEST_EVALUATION",
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            calibration_summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------------------
    # SAVE DECISION-CHANGE DETAILS
    # -----------------------------------------------------------------

    changed_output = (
        OUTPUT_DIR
        / "fusion_validation_decision_changes.csv"
    )

    changed_df = pd.DataFrame(
        changed_records
    )

    changed_df.to_csv(
        changed_output,
        index=False,
    )

    # -----------------------------------------------------------------
    # FINAL OUTPUT
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "CALIBRATION COMPLETE"
    )
    print("=" * 80)

    print()
    print(
        "Saved all calibration results:"
    )

    print(
        OUTPUT_CSV
    )

    print()
    print(
        "Saved selected configuration:"
    )

    print(
        OUTPUT_SELECTED
    )

    print()
    print(
        "Saved validation detector features:"
    )

    print(
        OUTPUT_FEATURES
    )

    print()
    print(
        "Saved decision-change analysis:"
    )

    print(
        changed_output
    )

    print()
    print(
        "Saved calibration summary:"
    )

    print(
        OUTPUT_JSON
    )

    print()
    print(
        "FINAL TEST SET REMAINS UNTOUCHED."
    )

    print()
    print(
        "Selected configuration is now ready "
        "to be frozen and evaluated once on "
        "the held-out final test set."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()