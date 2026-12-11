from pathlib import Path
import json

import numpy as np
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


BASE = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE
    / "datasets"
    / "processed"
    / "targeted_challenge_set_v1.csv"
)

MODEL_V1 = BASE / "models" / "final_roberta"
MODEL_V2 = BASE / "models" / "final_roberta_v2"

RESULT_PATH = (
    BASE
    / "results"
    / "targeted_challenge_v1_comparison.csv"
)

PREDICTION_PATH = (
    BASE
    / "results"
    / "targeted_challenge_v1_predictions.csv"
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def load_model(model_path):

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path)
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def predict(messages, tokenizer, model):

    predictions = []
    probabilities = []

    with torch.no_grad():

        for message in messages:

            encoded = tokenizer(
                message,
                truncation=True,
                padding=True,
                max_length=128,
                return_tensors="pt",
            )

            encoded = {
                key: value.to(DEVICE)
                for key, value in encoded.items()
            }

            outputs = model(**encoded)

            probs = torch.softmax(
                outputs.logits,
                dim=-1,
            )[0]

            predicted_label = int(
                torch.argmax(probs).item()
            )

            smishing_probability = float(
                probs[1].item()
            )

            predictions.append(predicted_label)
            probabilities.append(
                smishing_probability
            )

    return predictions, probabilities


def calculate_metrics(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "specificity": (
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():

    print("=" * 70)
    print("SMISHSENTINEL TARGETED CHALLENGE EVALUATION")
    print("=" * 70)

    print(f"\nDevice: {DEVICE}")

    df = pd.read_csv(DATA_PATH)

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

    print(f"Challenge samples: {len(df)}")
    print(
        f"Legitimate: {sum(x == 0 for x in y_true)}"
    )
    print(
        f"Smishing:   {sum(x == 1 for x in y_true)}"
    )

    # ---------------------------------------------------------
    # V1
    # ---------------------------------------------------------

    print("\nLoading RoBERTa V1...")

    tokenizer_v1, model_v1 = load_model(
        MODEL_V1
    )

    pred_v1, prob_v1 = predict(
        messages,
        tokenizer_v1,
        model_v1,
    )

    metrics_v1 = calculate_metrics(
        y_true,
        pred_v1,
    )

    print("\nRoBERTa V1")
    print(
        f"Accuracy:    {metrics_v1['accuracy']:.4%}"
    )
    print(
        f"Precision:   {metrics_v1['precision']:.4%}"
    )
    print(
        f"Recall:      {metrics_v1['recall']:.4%}"
    )
    print(
        f"F1:          {metrics_v1['f1']:.4%}"
    )
    print(
        f"Specificity: {metrics_v1['specificity']:.4%}"
    )
    print(
        f"TN={metrics_v1['tn']} "
        f"FP={metrics_v1['fp']} "
        f"FN={metrics_v1['fn']} "
        f"TP={metrics_v1['tp']}"
    )

    # ---------------------------------------------------------
    # V2
    # ---------------------------------------------------------

    print("\nLoading RoBERTa V2...")

    tokenizer_v2, model_v2 = load_model(
        MODEL_V2
    )

    pred_v2, prob_v2 = predict(
        messages,
        tokenizer_v2,
        model_v2,
    )

    metrics_v2 = calculate_metrics(
        y_true,
        pred_v2,
    )

    print("\nRoBERTa V2")
    print(
        f"Accuracy:    {metrics_v2['accuracy']:.4%}"
    )
    print(
        f"Precision:   {metrics_v2['precision']:.4%}"
    )
    print(
        f"Recall:      {metrics_v2['recall']:.4%}"
    )
    print(
        f"F1:          {metrics_v2['f1']:.4%}"
    )
    print(
        f"Specificity: {metrics_v2['specificity']:.4%}"
    )
    print(
        f"TN={metrics_v2['tn']} "
        f"FP={metrics_v2['fp']} "
        f"FN={metrics_v2['fn']} "
        f"TP={metrics_v2['tp']}"
    )

    # ---------------------------------------------------------
    # Per-category results
    # ---------------------------------------------------------

    df["v1_prediction"] = pred_v1
    df["v1_smishing_probability"] = prob_v1

    df["v2_prediction"] = pred_v2
    df["v2_smishing_probability"] = prob_v2

    categories = []

    for category, group in df.groupby("category"):

        y_category = group["label"].tolist()

        p1 = group["v1_prediction"].tolist()
        p2 = group["v2_prediction"].tolist()

        m1 = calculate_metrics(
            y_category,
            p1,
        )

        m2 = calculate_metrics(
            y_category,
            p2,
        )

        categories.append({
            "category": category,
            "samples": len(group),

            "v1_accuracy": m1["accuracy"],
            "v1_precision": m1["precision"],
            "v1_recall": m1["recall"],
            "v1_f1": m1["f1"],

            "v2_accuracy": m2["accuracy"],
            "v2_precision": m2["precision"],
            "v2_recall": m2["recall"],
            "v2_f1": m2["f1"],
        })

    category_df = pd.DataFrame(
        categories
    )

    # ---------------------------------------------------------
    # Decision changes
    # ---------------------------------------------------------

    changed = (
        df["v1_prediction"]
        != df["v2_prediction"]
    )

    improved = (
        (df["v1_prediction"] != df["label"])
        & (df["v2_prediction"] == df["label"])
    )

    degraded = (
        (df["v1_prediction"] == df["label"])
        & (df["v2_prediction"] != df["label"])
    )

    print("\n" + "=" * 70)
    print("V1 → V2 CHANGES")
    print("=" * 70)

    print(
        f"Decision changes: {changed.sum()}"
    )

    print(
        f"Improved cases:   {improved.sum()}"
    )

    print(
        f"Degraded cases:   {degraded.sum()}"
    )

    # ---------------------------------------------------------
    # Show changed cases
    # ---------------------------------------------------------

    changed_df = df[changed].copy()

    if len(changed_df) > 0:

        print("\nChanged cases:")

        for _, row in changed_df.iterrows():

            print("\n" + "-" * 60)

            print(
                f"{row['record_id']} "
                f"[{row['category']}]"
            )

            print(
                f"Message: {row['message']}"
            )

            print(
                f"True label: {row['label']}"
            )

            print(
                f"V1: {row['v1_prediction']} "
                f"({row['v1_smishing_probability']:.4f})"
            )

            print(
                f"V2: {row['v2_prediction']} "
                f"({row['v2_smishing_probability']:.4f})"
            )

    # ---------------------------------------------------------
    # Save results
    # ---------------------------------------------------------

    RESULT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = [
        {
            "model": "RoBERTa V1",
            **metrics_v1,
        },
        {
            "model": "RoBERTa V2",
            **metrics_v2,
        },
    ]

    summary_df = pd.DataFrame(
        summary_rows
    )

    summary_df.to_csv(
        RESULT_PATH,
        index=False,
    )

    df.to_csv(
        PREDICTION_PATH,
        index=False,
    )

    print("\nCategory results:")
    print(
        category_df.to_string(
            index=False
        )
    )

    print(
        f"\nSaved summary: {RESULT_PATH}"
    )

    print(
        f"Saved predictions: {PREDICTION_PATH}"
    )

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()