from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message


INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "notification_challenge_set.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "notification_challenge_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "notification_challenge_summary.json"


print("=" * 78)
print("SmishSentinel - Notification Challenge Evaluation")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(f"\nInput: {INPUT_FILE}")
print(f"Total cases: {len(df)}")

predictions = []
probabilities = []
risk_scores = []
social_scores = []
url_scores = []
obfuscation_flags = []
runtimes = []

print("\nRunning frozen SmishSentinel analyzer...\n")

for index, row in df.iterrows():

    start = time.perf_counter()

    result = analyze_message(row["message"])

    elapsed = time.perf_counter() - start

    text_result = result["text_analysis"]
    social_result = result["social_engineering_analysis"]
    url_result = result["url_analysis"]
    preprocessing = result["preprocessing"]
    threat_report = result["threat_report"]

    predicted_label = (
        1 if text_result["predicted_label"] == "smishing" else 0
    )

    predictions.append(predicted_label)
    probabilities.append(text_result["smishing_score"])
    risk_scores.append(threat_report["risk_score"])
    social_scores.append(social_result["risk_score"])
    url_scores.append(url_result["risk_score"])
    obfuscation_flags.append(
        bool(preprocessing["obfuscation_detected"])
    )
    runtimes.append(elapsed)

    status = "PASS" if predicted_label == int(row["label"]) else "MISMATCH"

    print(
        f"[{index + 1:02d}/{len(df)}] "
        f"{row['id']:<6} "
        f"{status:<9} "
        f"Expected={int(row['label'])} "
        f"Predicted={predicted_label} "
        f"RoBERTa={text_result['smishing_score']:.4f} "
        f"Risk={threat_report['risk_score']:.4f}"
    )


df["predicted_label"] = predictions
df["roberta_smishing_probability"] = probabilities
df["risk_score"] = risk_scores
df["social_engineering_score"] = social_scores
df["url_risk_score"] = url_scores
df["obfuscation_detected"] = obfuscation_flags
df["correct"] = df["label"] == df["predicted_label"]

df.to_csv(
    RESULTS_FILE,
    index=False,
    encoding="utf-8",
)


y_true = df["label"].astype(int)
y_pred = df["predicted_label"].astype(int)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(
    y_true,
    y_pred,
    zero_division=0,
)
recall = recall_score(
    y_true,
    y_pred,
    zero_division=0,
)
f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0,
)

tn, fp, fn, tp = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
).ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0.0

category_results = []

for category, group in df.groupby("category"):

    category_results.append(
        {
            "category": category,
            "total": int(len(group)),
            "correct": int(group["correct"].sum()),
            "errors": int((~group["correct"]).sum()),
            "accuracy": float(group["correct"].mean()),
        }
    )


summary = {
    "experiment": "Notification Challenge Set v1",
    "methodology": {
        "model": "Frozen RoBERTa",
        "model_path": str(
            PROJECT_ROOT / "models" / "final_roberta"
        ),
        "training_performed": False,
        "retraining_performed": False,
        "threshold_tuning": False,
        "dataset_modification": False,
        "research_test_set_modified": False,
    },
    "dataset": {
        "total": int(len(df)),
        "legitimate": int((df["label"] == 0).sum()),
        "smishing": int((df["label"] == 1).sum()),
    },
    "overall_metrics": {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "total_errors": int((~df["correct"]).sum()),
    },
    "category_results": category_results,
    "runtime": {
        "total_seconds": float(sum(runtimes)),
        "mean_seconds_per_message": float(
            sum(runtimes) / len(runtimes)
        ),
    },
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
print("RESULTS")
print("=" * 78)

print(f"Accuracy     : {accuracy * 100:.2f}%")
print(f"Precision    : {precision * 100:.2f}%")
print(f"Recall       : {recall * 100:.2f}%")
print(f"F1           : {f1 * 100:.2f}%")
print(f"Specificity  : {specificity * 100:.2f}%")

print("\nCONFUSION MATRIX")
print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")

print("\nCATEGORY RESULTS")

for item in category_results:
    print(
        f"{item['category']:<30} "
        f"{item['correct']}/{item['total']} "
        f"({item['accuracy'] * 100:.2f}%)"
    )

print("\nFILES SAVED")
print(RESULTS_FILE)
print(SUMMARY_FILE)

print("\n" + "=" * 78)
print("Notification challenge evaluation complete.")
print("=" * 78)