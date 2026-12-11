"""
SmishSentinel - Ablation Study

Purpose
-------
Measure the contribution of each auxiliary component when combined
with the frozen RoBERTa text detector.

Configurations
--------------
A. RoBERTa only
B. RoBERTa + Social Engineering
C. RoBERTa + Obfuscation
D. RoBERTa + URL Intelligence
E. RoBERTa + Social Engineering + Obfuscation
F. RoBERTa + Social Engineering + URL + Obfuscation

IMPORTANT
---------
- No model retraining.
- No test-set modification.
- No threshold tuning.
- Existing fusion weights remain unchanged.
- Existing fusion thresholds remain unchanged.
- This experiment evaluates the predefined architecture only.

The final test set remains locked.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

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
from app.detectors.social_engineering import (
    analyze_social_engineering,
)
from app.detectors.url_detector import (
    analyze_urls,
)
from app.fusion.risk_engine import (
    fuse_risk,
)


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
    / "ablation_predictions.csv"
)

OUTPUT_JSON = (
    ROOT
    / "results"
    / "metrics"
    / "ablation_summary.json"
)

OUTPUT_TABLE = (
    ROOT
    / "results"
    / "metrics"
    / "ablation_comparison.csv"
)


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------

MAX_LENGTH = 128
BATCH_SIZE = 16

# Existing SmishSentinel thresholds.
# These are NOT optimized using the final test set.

SMISHING_THRESHOLD = 0.70
SUSPICIOUS_THRESHOLD = 0.40


# ---------------------------------------------------------------------
# ABLATION CONFIGURATIONS
# ---------------------------------------------------------------------

CONFIGURATIONS = {
    "A_RoBERTa_Only": {
        "social": False,
        "url": False,
        "obfuscation": False,
    },

    "B_RoBERTa_Plus_Social": {
        "social": True,
        "url": False,
        "obfuscation": False,
    },

    "C_RoBERTa_Plus_Obfuscation": {
        "social": False,
        "url": False,
        "obfuscation": True,
    },

    "D_RoBERTa_Plus_URL": {
        "social": False,
        "url": True,
        "obfuscation": False,
    },

    "E_RoBERTa_Plus_Social_Obfuscation": {
        "social": True,
        "url": False,
        "obfuscation": True,
    },

    "F_Full_Fusion": {
        "social": True,
        "url": True,
        "obfuscation": True,
    },
}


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
    """Calculate standard binary classification metrics."""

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
    print("Loading frozen RoBERTa...")
    print(MODEL_PATH)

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
    """
    Run frozen RoBERTa and return the smishing
    probability for every test message.
    """

    probabilities = []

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

            probabilities_batch = (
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
                for value in probabilities_batch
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


def binary_prediction(
    risk_score: float,
) -> int:
    """
    Existing SmishSentinel binary decision rule.

    >= 0.70 -> smishing
    < 0.70  -> non-smishing
    """

    return int(
        risk_score
        >= SMISHING_THRESHOLD
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)
    print(
        "SmishSentinel - Ablation Study"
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
        "  - No threshold tuning"
    )
    print(
        "  - No fusion-weight tuning"
    )
    print(
        "  - Existing detectors remain frozen"
    )

    # -----------------------------------------------------------------
    # LOAD TEST SET
    # -----------------------------------------------------------------

    print()
    print(
        "Loading final test set:"
    )

    print(TEST_PATH)

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test set not found:\n"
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
    # LOAD ROBERTA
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

    # -----------------------------------------------------------------
    # RUN ROBERTA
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
            "does not match test-set size."
        )

    # -----------------------------------------------------------------
    # RUN AUXILIARY DETECTORS ONCE
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "RUNNING AUXILIARY DETECTORS"
    )
    print("=" * 80)

    auxiliary_results = []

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

        auxiliary_results.append(
            {
                "social_engineering_score":
                    social_score,

                "url_risk_score":
                    url_score,

                "obfuscation_score":
                    obfuscation_score,
            }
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
    # CREATE BASE DATA
    # -----------------------------------------------------------------

    base = pd.DataFrame(
        {
            "record_id":
                df["record_id"].values,

            "message":
                df["message"].values,

            "true_label":
                df["label"].values,

            "roberta_probability":
                roberta_probabilities,

            "social_engineering_score":
                [
                    item[
                        "social_engineering_score"
                    ]
                    for item in auxiliary_results
                ],

            "url_risk_score":
                [
                    item[
                        "url_risk_score"
                    ]
                    for item in auxiliary_results
                ],

            "obfuscation_score":
                [
                    item[
                        "obfuscation_score"
                    ]
                    for item in auxiliary_results
                ],
        }
    )

    y_true = (
        base["true_label"]
        .astype(int)
        .tolist()
    )

    # -----------------------------------------------------------------
    # ABLATION EXECUTION
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "RUNNING ABLATION CONFIGURATIONS"
    )
    print("=" * 80)

    all_metrics = []

    # IMPORTANT:
    # Store Python lists consistently.
    prediction_columns: dict[
        str,
        list[Any],
    ] = {
        "record_id":
            base["record_id"].tolist(),

        "true_label":
            base["true_label"].tolist(),
    }

    for (
        configuration_name,
        configuration,
    ) in CONFIGURATIONS.items():

        print()
        print(
            configuration_name
        )

        print("-" * 80)

        # -------------------------------------------------------------
        # Frozen RoBERTa probability
        # -------------------------------------------------------------

        text_scores = (
            base[
                "roberta_probability"
            ]
            .astype(float)
            .tolist()
        )

        # -------------------------------------------------------------
        # Enable/disable auxiliary signals
        # -------------------------------------------------------------

        if configuration["social"]:

            social_scores = (
                base[
                    "social_engineering_score"
                ]
                .astype(float)
                .tolist()
            )

        else:

            social_scores = [
                0.0
                for _ in text_scores
            ]

        if configuration["url"]:

            url_scores = (
                base[
                    "url_risk_score"
                ]
                .astype(float)
                .tolist()
            )

        else:

            url_scores = [
                0.0
                for _ in text_scores
            ]

        if configuration[
            "obfuscation"
        ]:

            obfuscation_scores = (
                base[
                    "obfuscation_score"
                ]
                .astype(float)
                .tolist()
            )

        else:

            obfuscation_scores = [
                0.0
                for _ in text_scores
            ]

        # -------------------------------------------------------------
        # Fusion
        # -------------------------------------------------------------

        predictions = []
        risk_scores = []
        risk_levels = []

        for index in range(
            len(text_scores)
        ):

            fusion_result = fuse_risk(
                text_score=
                    text_scores[index],

                social_engineering_score=
                    social_scores[index],

                url_score=
                    url_scores[index],

                obfuscation_score=
                    obfuscation_scores[index],
            )

            risk_score = safe_float(
                fusion_result.get(
                    "risk_score",
                    0.0,
                )
            )

            risk_level = str(
                fusion_result.get(
                    "risk_level",
                    "safe",
                )
            )

            prediction = (
                binary_prediction(
                    risk_score
                )
            )

            risk_scores.append(
                risk_score
            )

            risk_levels.append(
                risk_level
            )

            predictions.append(
                prediction
            )

        metrics = calculate_metrics(
            y_true,
            predictions,
        )

        metrics["configuration"] = (
            configuration_name
        )

        metrics["social_enabled"] = (
            configuration["social"]
        )

        metrics["url_enabled"] = (
            configuration["url"]
        )

        metrics["obfuscation_enabled"] = (
            configuration["obfuscation"]
        )

        all_metrics.append(
            metrics
        )

        prediction_columns[
            f"{configuration_name}_prediction"
        ] = predictions

        prediction_columns[
            f"{configuration_name}_risk_score"
        ] = risk_scores

        prediction_columns[
            f"{configuration_name}_risk_level"
        ] = risk_levels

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

    # -----------------------------------------------------------------
    # RESULTS TABLE
    # -----------------------------------------------------------------

    metrics_df = pd.DataFrame(
        all_metrics
    )

    metrics_df = metrics_df[
        [
            "configuration",
            "social_enabled",
            "url_enabled",
            "obfuscation_enabled",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
            "total_errors",
        ]
    ]

    # -----------------------------------------------------------------
    # BASELINE DELTAS
    # -----------------------------------------------------------------

    baseline = metrics_df.iloc[0]

    metrics_df[
        "accuracy_delta_pp"
    ] = (
        metrics_df["accuracy"]
        - baseline["accuracy"]
    ) * 100

    metrics_df[
        "precision_delta_pp"
    ] = (
        metrics_df["precision"]
        - baseline["precision"]
    ) * 100

    metrics_df[
        "recall_delta_pp"
    ] = (
        metrics_df["recall"]
        - baseline["recall"]
    ) * 100

    metrics_df[
        "f1_delta_pp"
    ] = (
        metrics_df["f1"]
        - baseline["f1"]
    ) * 100

    metrics_df[
        "error_delta"
    ] = (
        metrics_df["total_errors"]
        - baseline["total_errors"]
    )

    # -----------------------------------------------------------------
    # DECISION CHANGE ANALYSIS
    # -----------------------------------------------------------------

    baseline_predictions = (
        prediction_columns[
            "A_RoBERTa_Only_prediction"
        ]
    )

    decision_change_summary = {}

    for configuration_name in CONFIGURATIONS:

        if (
            configuration_name
            == "A_RoBERTa_Only"
        ):
            continue

        predictions = (
            prediction_columns[
                f"{configuration_name}_prediction"
            ]
        )

        changed = 0
        improved = 0
        degraded = 0

        for index in range(
            len(y_true)
        ):

            baseline_prediction = int(
                baseline_predictions[index]
            )

            new_prediction = int(
                predictions[index]
            )

            true_label = int(
                y_true[index]
            )

            if (
                baseline_prediction
                != new_prediction
            ):

                changed += 1

                baseline_correct = (
                    baseline_prediction
                    == true_label
                )

                new_correct = (
                    new_prediction
                    == true_label
                )

                if (
                    not baseline_correct
                    and new_correct
                ):

                    improved += 1

                elif (
                    baseline_correct
                    and not new_correct
                ):

                    degraded += 1

        decision_change_summary[
            configuration_name
        ] = {
            "changed": changed,
            "improved": improved,
            "degraded": degraded,
        }

    # -----------------------------------------------------------------
    # AUXILIARY COVERAGE
    # -----------------------------------------------------------------

    meaningful_social = (
        base[
            "social_engineering_score"
        ]
        >= 0.40
    )

    meaningful_url = (
        base[
            "url_risk_score"
        ]
        >= 0.40
    )

    obfuscation_present = (
        base[
            "obfuscation_score"
        ]
        > 0.0
    )

    auxiliary_coverage = {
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
                obfuscation_present.sum()
            ),
    }

    # -----------------------------------------------------------------
    # PRINT FINAL COMPARISON
    # -----------------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "ABLATION STUDY COMPARISON"
    )
    print("=" * 80)

    print()

    print(
        f"{'Configuration':<38}"
        f"{'Accuracy':>11}"
        f"{'Precision':>11}"
        f"{'Recall':>11}"
        f"{'F1':>11}"
        f"{'Errors':>9}"
    )

    print("-" * 95)

    for _, row in metrics_df.iterrows():

        print(
            f"{row['configuration']:<38}"
            f"{row['accuracy'] * 100:>10.4f}%"
            f"{row['precision'] * 100:>10.4f}%"
            f"{row['recall'] * 100:>10.4f}%"
            f"{row['f1'] * 100:>10.4f}%"
            f"{int(row['total_errors']):>9}"
        )

    # -----------------------------------------------------------------
    # DECISION CHANGES
    # -----------------------------------------------------------------

    print()
    print(
        "DECISION CHANGES VS ROBERTA"
    )

    print("-" * 80)

    for (
        configuration_name,
        values,
    ) in decision_change_summary.items():

        print()
        print(
            configuration_name
        )

        print(
            f"  Changed   : "
            f"{values['changed']}"
        )

        print(
            f"  Improved  : "
            f"{values['improved']}"
        )

        print(
            f"  Degraded  : "
            f"{values['degraded']}"
        )

    # -----------------------------------------------------------------
    # AUXILIARY COVERAGE
    # -----------------------------------------------------------------

    print()
    print(
        "AUXILIARY SIGNAL COVERAGE"
    )

    print("-" * 80)

    print(
        f"Meaningful social-engineering "
        f"signals : "
        f"{auxiliary_coverage['meaningful_social_engineering']}"
    )

    print(
        f"Meaningful URL signals : "
        f"{auxiliary_coverage['meaningful_url']}"
    )

    print(
        f"Obfuscation detected : "
        f"{auxiliary_coverage['obfuscation_detected']}"
    )

    # -----------------------------------------------------------------
    # BEST CONFIGURATION
    # -----------------------------------------------------------------

    best_f1_row = metrics_df.loc[
        metrics_df["f1"].idxmax()
    ]

    best_accuracy_row = metrics_df.loc[
        metrics_df["accuracy"].idxmax()
    ]

    print()
    print(
        "BEST CONFIGURATION"
    )

    print("-" * 80)

    print(
        f"Best F1       : "
        f"{best_f1_row['configuration']} "
        f"({best_f1_row['f1'] * 100:.4f}%)"
    )

    print(
        f"Best Accuracy : "
        f"{best_accuracy_row['configuration']} "
        f"({best_accuracy_row['accuracy'] * 100:.4f}%)"
    )

    # -----------------------------------------------------------------
    # SAVE PREDICTIONS
    # -----------------------------------------------------------------

    prediction_df = pd.DataFrame(
        prediction_columns
    )

    OUTPUT_CSV.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    prediction_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE COMPARISON TABLE
    # -----------------------------------------------------------------

    metrics_df.to_csv(
        OUTPUT_TABLE,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE JSON SUMMARY
    # -----------------------------------------------------------------

    summary = {
        "experiment":
            "SmishSentinel ablation study",

        "methodology": {
            "test_set":
                str(TEST_PATH),

            "model":
                "Frozen RoBERTa",

            "max_length":
                MAX_LENGTH,

            "batch_size":
                BATCH_SIZE,

            "smishing_threshold":
                SMISHING_THRESHOLD,

            "suspicious_threshold":
                SUSPICIOUS_THRESHOLD,

            "model_retraining":
                False,

            "test_set_tuning":
                False,

            "fusion_weight_tuning":
                False,
        },

        "test_set": {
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

        "configurations":
            metrics_df.to_dict(
                orient="records"
            ),

        "decision_changes":
            decision_change_summary,

        "auxiliary_signal_coverage":
            auxiliary_coverage,

        "best_f1_configuration":
            str(
                best_f1_row[
                    "configuration"
                ]
            ),

        "best_f1":
            float(
                best_f1_row["f1"]
            ),

        "best_accuracy_configuration":
            str(
                best_accuracy_row[
                    "configuration"
                ]
            ),

        "best_accuracy":
            float(
                best_accuracy_row[
                    "accuracy"
                ]
            ),

        "runtime_seconds": {
            "roberta":
                roberta_runtime,

            "auxiliary_detectors":
                auxiliary_runtime,
        },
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
    # FINAL STATUS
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
        "Saved ablation comparison:"
    )

    print(
        OUTPUT_TABLE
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
        "Ablation study completed."
    )

    print("=" * 80)


if __name__ == "__main__":
    main()