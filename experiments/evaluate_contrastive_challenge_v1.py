from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

from transformers import AutoTokenizer, AutoModelForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "datasets" / "processed" / "contrastive_intent_challenge_v1.csv"

MODEL_V1_PATH = PROJECT_ROOT / "models" / "final_roberta"
MODEL_V2_PATH = PROJECT_ROOT / "models" / "final_roberta_v2"

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = RESULTS_DIR / "contrastive_challenge_v1_v2_predictions.csv"
OUTPUT_JSON = RESULTS_DIR / "contrastive_challenge_v1_v2_results.json"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 128
BATCH_SIZE = 16


def load_model(model_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def predict(messages, tokenizer, model):
    predictions = []
    probabilities = []

    for start in range(0, len(messages), BATCH_SIZE):
        batch_messages = messages[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch_messages,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1)

        batch_predictions = torch.argmax(probs, dim=1).cpu().tolist()
        batch_probabilities = probs[:, 1].cpu().tolist()

        predictions.extend(batch_predictions)
        probabilities.extend(batch_probabilities)

    return predictions, probabilities


def calculate_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_model(df, model_path, model_name):
    print("\n" + "=" * 70)
    print(f"EVALUATING {model_name}")
    print("=" * 70)

    tokenizer, model = load_model(model_path)

    predictions, probabilities = predict(
        df["message"].tolist(),
        tokenizer,
        model,
    )

    metrics = calculate_metrics(
        df["label"].tolist(),
        predictions,
    )

    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1:          {metrics['f1']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(
        f"Confusion Matrix: "
        f"TN={metrics['tn']} FP={metrics['fp']} "
        f"FN={metrics['fn']} TP={metrics['tp']}"
    )

    return predictions, probabilities, metrics


def category_metrics(df, prediction_column):
    results = {}

    for category, group in df.groupby("category"):
        y_true = group["label"].tolist()
        y_pred = group[prediction_column].tolist()

        results[category] = calculate_metrics(y_true, y_pred)

    return results


def main():

    print("=" * 70)
    print("CONTRASTIVE INTENT CHALLENGE")
    print("RoBERTa V1 vs RoBERTa V2")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "record_id",
        "message",
        "label",
        "pair_id",
        "category",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    print(f"\nDataset: {DATA_PATH}")
    print(f"Samples: {len(df)}")
    print(f"Pairs:   {df['pair_id'].nunique()}")
    print(f"Device:  {DEVICE}")

    # ------------------------------------------------------------
    # V1
    # ------------------------------------------------------------

    v1_pred, v1_prob, v1_metrics = evaluate_model(
        df,
        MODEL_V1_PATH,
        "RoBERTa V1",
    )

    # ------------------------------------------------------------
    # V2
    # ------------------------------------------------------------

    v2_pred, v2_prob, v2_metrics = evaluate_model(
        df,
        MODEL_V2_PATH,
        "RoBERTa V2",
    )

    # ------------------------------------------------------------
    # Store predictions
    # ------------------------------------------------------------

    results_df = df.copy()

    results_df["v1_prediction"] = v1_pred
    results_df["v1_smishing_probability"] = v1_prob

    results_df["v2_prediction"] = v2_pred
    results_df["v2_smishing_probability"] = v2_prob

    results_df["v1_correct"] = (
        results_df["label"] == results_df["v1_prediction"]
    )

    results_df["v2_correct"] = (
        results_df["label"] == results_df["v2_prediction"]
    )

    results_df["v2_improved"] = (
        (~results_df["v1_correct"])
        & (results_df["v2_correct"])
    )

    results_df["v2_degraded"] = (
        (results_df["v1_correct"])
        & (~results_df["v2_correct"])
    )

    # ------------------------------------------------------------
    # Category metrics
    # ------------------------------------------------------------

    v1_category = category_metrics(
        results_df,
        "v1_prediction",
    )

    v2_category = category_metrics(
        results_df,
        "v2_prediction",
    )

    # ------------------------------------------------------------
    # Pair analysis
    # ------------------------------------------------------------

    pair_results = []

    for pair_id, group in results_df.groupby("pair_id"):

        if len(group) != 2:
            continue

        v1_pair_correct = int(group["v1_correct"].all())
        v2_pair_correct = int(group["v2_correct"].all())

        v1_legit = group[group["label"] == 0]
        v1_smish = group[group["label"] == 1]

        v2_legit = group[group["label"] == 0]
        v2_smish = group[group["label"] == 1]

        v1_legit_pred = (
            int(v1_legit.iloc[0]["v1_prediction"])
            if len(v1_legit)
            else None
        )

        v1_smish_pred = (
            int(v1_smish.iloc[0]["v1_prediction"])
            if len(v1_smish)
            else None
        )

        v2_legit_pred = (
            int(v2_legit.iloc[0]["v2_prediction"])
            if len(v2_legit)
            else None
        )

        v2_smish_pred = (
            int(v2_smish.iloc[0]["v2_prediction"])
            if len(v2_smish)
            else None
        )

        pair_results.append(
            {
                "pair_id": pair_id,
                "category": group.iloc[0]["category"],
                "v1_pair_correct": v1_pair_correct,
                "v2_pair_correct": v2_pair_correct,
                "v1_legitimate_prediction": v1_legit_pred,
                "v1_smishing_prediction": v1_smish_pred,
                "v2_legitimate_prediction": v2_legit_pred,
                "v2_smishing_prediction": v2_smish_pred,
            }
        )

    pair_df = pd.DataFrame(pair_results)

    # ------------------------------------------------------------
    # Overall comparison
    # ------------------------------------------------------------

    changed = results_df[
        results_df["v1_prediction"] != results_df["v2_prediction"]
    ]

    improved = results_df[results_df["v2_improved"]]
    degraded = results_df[results_df["v2_degraded"]]

    comparison = {
        "dataset": str(DATA_PATH),
        "samples": int(len(df)),
        "pairs": int(df["pair_id"].nunique()),
        "device": str(DEVICE),
        "v1": v1_metrics,
        "v2": v2_metrics,
        "delta": {
            "accuracy": v2_metrics["accuracy"] - v1_metrics["accuracy"],
            "precision": v2_metrics["precision"] - v1_metrics["precision"],
            "recall": v2_metrics["recall"] - v1_metrics["recall"],
            "f1": v2_metrics["f1"] - v1_metrics["f1"],
            "specificity": (
                v2_metrics["specificity"]
                - v1_metrics["specificity"]
            ),
        },
        "decision_changes": int(len(changed)),
        "improved": int(len(improved)),
        "degraded": int(len(degraded)),
        "v1_category_metrics": v1_category,
        "v2_category_metrics": v2_category,
        "pair_results": pair_results,
    }

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    results_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            comparison,
            f,
            indent=2,
        )

    # ------------------------------------------------------------
    # Print summary
    # ------------------------------------------------------------

    print("\n" + "=" * 70)
    print("OVERALL COMPARISON")
    print("=" * 70)

    print(
        f"V1 Accuracy: {v1_metrics['accuracy']:.2%}"
    )

    print(
        f"V2 Accuracy: {v2_metrics['accuracy']:.2%}"
    )

    print(
        f"Accuracy Δ:  "
        f"{comparison['delta']['accuracy']:+.2%}"
    )

    print(
        f"\nV1 F1: {v1_metrics['f1']:.2%}"
    )

    print(
        f"V2 F1: {v2_metrics['f1']:.2%}"
    )

    print(
        f"F1 Δ:  "
        f"{comparison['delta']['f1']:+.2%}"
    )

    print(
        f"\nDecision changes: {len(changed)}"
    )

    print(
        f"Improved:         {len(improved)}"
    )

    print(
        f"Degraded:         {len(degraded)}"
    )

    print("\n" + "=" * 70)
    print("CATEGORY PERFORMANCE — V1")
    print("=" * 70)

    for category, metrics in v1_category.items():
        print(
            f"{category:30s} "
            f"Accuracy={metrics['accuracy']:.2%} "
            f"F1={metrics['f1']:.2%}"
        )

    print("\n" + "=" * 70)
    print("CATEGORY PERFORMANCE — V2")
    print("=" * 70)

    for category, metrics in v2_category.items():
        print(
            f"{category:30s} "
            f"Accuracy={metrics['accuracy']:.2%} "
            f"F1={metrics['f1']:.2%}"
        )

    print("\n" + "=" * 70)
    print("PAIR-LEVEL CONSISTENCY")
    print("=" * 70)

    print(
        f"V1 correctly classified both messages: "
        f"{pair_df['v1_pair_correct'].sum()}/{len(pair_df)}"
    )

    print(
        f"V2 correctly classified both messages: "
        f"{pair_df['v2_pair_correct'].sum()}/{len(pair_df)}"
    )

    print("\n" + "=" * 70)
    print("V1 → V2 IMPROVEMENTS")
    print("=" * 70)

    if len(improved) == 0:
        print("No improved samples.")
    else:
        for _, row in improved.iterrows():
            print(
                f"{row['record_id']} | "
                f"{row['category']} | "
                f"{row['message']}"
            )

    print("\n" + "=" * 70)
    print("V1 → V2 DEGRADATIONS")
    print("=" * 70)

    if len(degraded) == 0:
        print("No degraded samples.")
    else:
        for _, row in degraded.iterrows():
            print(
                f"{row['record_id']} | "
                f"{row['category']} | "
                f"{row['message']}"
            )

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()