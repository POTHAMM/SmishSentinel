from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message
from notification_intent_detector import analyze_notification_intent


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

OUTPUT_FILE = (
    OUTPUT_DIR
    / "confidence_aware_integration_validation.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "confidence_aware_integration_validation_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def calculate_metrics(y_true, y_pred):
    tp = sum(
        true == 1 and pred == 1
        for true, pred in zip(y_true, y_pred)
    )

    tn = sum(
        true == 0 and pred == 0
        for true, pred in zip(y_true, y_pred)
    )

    fp = sum(
        true == 0 and pred == 1
        for true, pred in zip(y_true, y_pred)
    )

    fn = sum(
        true == 1 and pred == 0
        for true, pred in zip(y_true, y_pred)
    )

    total = len(y_true)

    accuracy = (tp + tn) / total if total else 0.0

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "total_errors": fp + fn,
    }


def confidence_band(probability: float) -> str:
    """
    Probability is P(smishing).

    High-confidence:
        < 0.20 or > 0.80

    Moderate:
        0.20-0.35 or 0.65-0.80

    Borderline:
        0.35-0.65
    """

    distance = abs(
        probability - 0.50
    )

    if distance <= 0.15:
        return "borderline"

    if distance <= 0.30:
        return "moderate"

    return "high"


def confidence_aware_decision(
    roberta_probability: float,
    notification_score: float,
    malicious_intent_score: float,
    intent: str,
) -> dict:

    band = confidence_band(
        roberta_probability
    )

    roberta_prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    # --------------------------------------------------------------
    # HIGH CONFIDENCE
    #
    # Do not allow contextual detectors to override RoBERTa.
    # --------------------------------------------------------------

    if band == "high":

        return {
            "prediction": roberta_prediction,
            "band": band,
            "reason":
                "high_confidence_roberta_preserved",
        }

    # --------------------------------------------------------------
    # MODERATE / BORDERLINE
    #
    # Context may assist.
    # --------------------------------------------------------------

    if (
        intent == "malicious_notification"
        and malicious_intent_score >= 0.60
    ):

        return {
            "prediction": 1,
            "band": band,
            "reason":
                "context_supported_malicious_notification",
        }

    if (
        intent == "benign_notification"
        and notification_score >= 0.50
        and malicious_intent_score < 0.40
    ):

        return {
            "prediction": 0,
            "band": band,
            "reason":
                "context_supported_benign_notification",
        }

    return {
        "prediction": roberta_prediction,
        "band": band,
        "reason":
            "roberta_preserved_no_strong_context",
    }


print("=" * 78)
print(
    "SmishSentinel - Confidence-Aware "
    "Contextual Integration"
)
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(
    f"\nValidation samples: {len(df)}"
)

results = []

for index, row in df.iterrows():

    if index % 250 == 0:
        print(
            f"Processing "
            f"{index}/{len(df)}..."
        )

    message = str(row["message"])
    true_label = int(row["label"])

    analysis = analyze_message(
        message
    )

    roberta_probability = float(
        analysis[
            "text_analysis"
        ][
            "smishing_score"
        ]
    )

    roberta_prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    context = (
        analyze_notification_intent(
            message
        )
    )

    notification_score = float(
        context[
            "notification_score"
        ]
    )

    malicious_intent_score = float(
        context[
            "malicious_intent_score"
        ]
    )

    intent = context["intent"]

    integrated = (
        confidence_aware_decision(
            roberta_probability,
            notification_score,
            malicious_intent_score,
            intent,
        )
    )

    integrated_prediction = (
        integrated["prediction"]
    )

    roberta_correct = (
        roberta_prediction == true_label
    )

    integrated_correct = (
        integrated_prediction == true_label
    )

    changed = (
        roberta_prediction
        != integrated_prediction
    )

    results.append(
        {
            "record_index": index,

            "record_id": row.get(
                "record_id",
                index,
            ),

            "label": true_label,

            "message": message,

            "roberta_probability":
                roberta_probability,

            "roberta_prediction":
                roberta_prediction,

            "confidence_band":
                integrated["band"],

            "notification_score":
                notification_score,

            "malicious_intent_score":
                malicious_intent_score,

            "notification_intent":
                intent,

            "integrated_prediction":
                integrated_prediction,

            "integration_reason":
                integrated["reason"],

            "roberta_correct":
                roberta_correct,

            "integrated_correct":
                integrated_correct,

            "decision_changed":
                changed,

            "signals":
                "|".join(
                    context.get(
                        "signals",
                        [],
                    )
                ),
        }
    )


results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
)


y_true = results_df[
    "label"
].tolist()

baseline = calculate_metrics(
    y_true,
    results_df[
        "roberta_prediction"
    ].tolist(),
)

integrated = calculate_metrics(
    y_true,
    results_df[
        "integrated_prediction"
    ].tolist(),
)


changed = results_df[
    results_df[
        "decision_changed"
    ]
]

improved = changed[
    changed["integrated_correct"]
    & ~changed["roberta_correct"]
]

degraded = changed[
    ~changed["integrated_correct"]
    & changed["roberta_correct"]
]


band_summary = {}

for band in [
    "high",
    "moderate",
    "borderline",
]:

    subset = results_df[
        results_df[
            "confidence_band"
        ] == band
    ]

    if len(subset) == 0:
        continue

    band_summary[band] = {
        "samples": int(len(subset)),

        "roberta_correct": int(
            subset[
                "roberta_correct"
            ].sum()
        ),

        "integrated_correct": int(
            subset[
                "integrated_correct"
            ].sum()
        ),

        "roberta_accuracy":
            float(
                subset[
                    "roberta_correct"
                ].mean()
            ),

        "integrated_accuracy":
            float(
                subset[
                    "integrated_correct"
                ].mean()
            ),

        "changed":
            int(
                subset[
                    "decision_changed"
                ].sum()
            ),
    }


summary = {
    "experiment":
        "Confidence-Aware Contextual Integration",

    "dataset": {
        "samples":
            int(len(results_df)),

        "legitimate":
            int(
                (results_df["label"] == 0)
                .sum()
            ),

        "smishing":
            int(
                (results_df["label"] == 1)
                .sum()
            ),
    },

    "methodology": {
        "roberta":
            "Frozen final RoBERTa",

        "notification_detector":
            "Notification Intent v2",

        "production_risk_engine_modified":
            False,

        "model_retrained":
            False,

        "final_test_used":
            False,

        "confidence_policy":
            "Context can influence moderate/"
            "borderline predictions only; "
            "high-confidence RoBERTa decisions "
            "are preserved.",
    },

    "baseline_roberta":
        baseline,

    "confidence_aware_integrated":
        integrated,

    "metric_delta": {
        "accuracy":
            integrated["accuracy"]
            - baseline["accuracy"],

        "precision":
            integrated["precision"]
            - baseline["precision"],

        "recall":
            integrated["recall"]
            - baseline["recall"],

        "f1":
            integrated["f1"]
            - baseline["f1"],

        "specificity":
            integrated["specificity"]
            - baseline["specificity"],

        "errors":
            integrated["total_errors"]
            - baseline["total_errors"],
    },

    "decision_changes": {
        "changed":
            int(len(changed)),

        "improved":
            int(len(improved)),

        "degraded":
            int(len(degraded)),
    },

    "confidence_band_analysis":
        band_summary,
}


with SUMMARY_FILE.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


print("\n" + "=" * 78)
print("BASELINE: FROZEN ROBERTA")
print("=" * 78)

print(
    f"Accuracy    : "
    f"{baseline['accuracy'] * 100:.4f}%"
)

print(
    f"Precision   : "
    f"{baseline['precision'] * 100:.4f}%"
)

print(
    f"Recall      : "
    f"{baseline['recall'] * 100:.4f}%"
)

print(
    f"F1          : "
    f"{baseline['f1'] * 100:.4f}%"
)

print(
    f"Specificity : "
    f"{baseline['specificity'] * 100:.4f}%"
)

print(
    f"FP          : "
    f"{baseline['false_positives']}"
)

print(
    f"FN          : "
    f"{baseline['false_negatives']}"
)


print("\n" + "=" * 78)
print("CONFIDENCE-AWARE INTEGRATION")
print("=" * 78)

print(
    f"Accuracy    : "
    f"{integrated['accuracy'] * 100:.4f}%"
)

print(
    f"Precision   : "
    f"{integrated['precision'] * 100:.4f}%"
)

print(
    f"Recall      : "
    f"{integrated['recall'] * 100:.4f}%"
)

print(
    f"F1          : "
    f"{integrated['f1'] * 100:.4f}%"
)

print(
    f"Specificity : "
    f"{integrated['specificity'] * 100:.4f}%"
)

print(
    f"FP          : "
    f"{integrated['false_positives']}"
)

print(
    f"FN          : "
    f"{integrated['false_negatives']}"
)


print("\n" + "=" * 78)
print("DECISION CHANGES")
print("=" * 78)

print(
    f"Changed   : {len(changed)}"
)

print(
    f"Improved  : {len(improved)}"
)

print(
    f"Degraded  : {len(degraded)}"
)


print("\n" + "=" * 78)
print("CONFIDENCE BANDS")
print("=" * 78)

for band, values in (
    band_summary.items()
):

    print(
        f"{band:<12} "
        f"samples={values['samples']:<5} "
        f"RoBERTa="
        f"{values['roberta_accuracy'] * 100:.2f}% "
        f"Integrated="
        f"{values['integrated_accuracy'] * 100:.2f}% "
        f"changed="
        f"{values['changed']}"
    )


print("\n" + "=" * 78)
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nExperiment complete.")
print("=" * 78)