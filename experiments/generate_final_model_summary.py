from pathlib import Path
import json
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
METRICS = RESULTS / "metrics"

OUTPUT_CSV = METRICS / "final_model_summary.csv"
OUTPUT_JSON = METRICS / "final_model_summary.json"


def main():

    print("=" * 80)
    print("SmishSentinel - Final Model Research Summary")
    print("=" * 80)

    # ============================================================
    # VERIFIED HELD-OUT TEST RESULTS
    # ============================================================

    v1 = {
        "accuracy": 0.993715,
        "precision": 0.998412,
        "recall": 0.994201,
        "f1": 0.996302,
        "specificity": 0.990923,
        "true_negative": 655,
        "false_positive": 6,
        "false_negative": 22,
        "true_positive": 3772,
    }

    v2 = {
        "accuracy": 0.994164,
        "precision": 0.998413,
        "recall": 0.994729,
        "f1": 0.996567,
        "specificity": 0.990923,
        "true_negative": 655,
        "false_positive": 6,
        "false_negative": 20,
        "true_positive": 3774,
    }

    TEST_SAMPLES = 4455

    # ============================================================
    # VERIFIED TARGETED CHALLENGE RESULTS
    # ============================================================

    targeted_v1 = {
        "accuracy": 0.533333,
        "precision": 0.547619,
        "recall": 0.920000,
        "f1": 0.686567,
        "specificity": 0.050000,
        "tn": 1,
        "fp": 19,
        "fn": 2,
        "tp": 23,
    }

    targeted_v2 = {
        "accuracy": 0.933333,
        "precision": 0.892857,
        "recall": 1.000000,
        "f1": 0.943396,
        "specificity": 0.850000,
        "tn": 17,
        "fp": 3,
        "fn": 0,
        "tp": 25,
    }

    TARGETED_SAMPLES = 45

    # ============================================================
    # VERIFIED CONTRASTIVE CHALLENGE RESULTS
    # ============================================================

    contrastive_v1 = {
        "accuracy": 0.600000,
        "precision": 0.555556,
        "recall": 1.000000,
        "f1": 0.714286,
        "specificity": 0.200000,
        "tn": 3,
        "fp": 12,
        "fn": 0,
        "tp": 15,
    }

    contrastive_v2 = {
        "accuracy": 0.966667,
        "precision": 0.937500,
        "recall": 1.000000,
        "f1": 0.967742,
        "specificity": 0.933333,
        "tn": 14,
        "fp": 1,
        "fn": 0,
        "tp": 15,
    }

    CONTRASTIVE_SAMPLES = 30
    CONTRASTIVE_PAIRS = 15

    # ============================================================
    # SUMMARY TABLE
    # ============================================================

    rows = [

        {
            "evaluation": "Held-out Test",
            "model": "RoBERTa V1",
            "samples": TEST_SAMPLES,
            "accuracy": v1["accuracy"],
            "precision": v1["precision"],
            "recall": v1["recall"],
            "f1": v1["f1"],
            "specificity": v1["specificity"],
            "false_positives": v1["false_positive"],
            "false_negatives": v1["false_negative"],
        },

        {
            "evaluation": "Held-out Test",
            "model": "RoBERTa V2",
            "samples": TEST_SAMPLES,
            "accuracy": v2["accuracy"],
            "precision": v2["precision"],
            "recall": v2["recall"],
            "f1": v2["f1"],
            "specificity": v2["specificity"],
            "false_positives": v2["false_positive"],
            "false_negatives": v2["false_negative"],
        },

        {
            "evaluation": "Targeted Challenge",
            "model": "RoBERTa V1",
            "samples": TARGETED_SAMPLES,
            "accuracy": targeted_v1["accuracy"],
            "precision": targeted_v1["precision"],
            "recall": targeted_v1["recall"],
            "f1": targeted_v1["f1"],
            "specificity": targeted_v1["specificity"],
            "false_positives": targeted_v1["fp"],
            "false_negatives": targeted_v1["fn"],
        },

        {
            "evaluation": "Targeted Challenge",
            "model": "RoBERTa V2",
            "samples": TARGETED_SAMPLES,
            "accuracy": targeted_v2["accuracy"],
            "precision": targeted_v2["precision"],
            "recall": targeted_v2["recall"],
            "f1": targeted_v2["f1"],
            "specificity": targeted_v2["specificity"],
            "false_positives": targeted_v2["fp"],
            "false_negatives": targeted_v2["fn"],
        },

        {
            "evaluation": "Contrastive Challenge",
            "model": "RoBERTa V1",
            "samples": CONTRASTIVE_SAMPLES,
            "accuracy": contrastive_v1["accuracy"],
            "precision": contrastive_v1["precision"],
            "recall": contrastive_v1["recall"],
            "f1": contrastive_v1["f1"],
            "specificity": contrastive_v1["specificity"],
            "false_positives": contrastive_v1["fp"],
            "false_negatives": contrastive_v1["fn"],
        },

        {
            "evaluation": "Contrastive Challenge",
            "model": "RoBERTa V2",
            "samples": CONTRASTIVE_SAMPLES,
            "accuracy": contrastive_v2["accuracy"],
            "precision": contrastive_v2["precision"],
            "recall": contrastive_v2["recall"],
            "f1": contrastive_v2["f1"],
            "specificity": contrastive_v2["specificity"],
            "false_positives": contrastive_v2["fp"],
            "false_negatives": contrastive_v2["fn"],
        },
    ]

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # ============================================================
    # V1 -> V2 CHANGES
    # ============================================================

    deltas = {
        "held_out_test": {
            "accuracy_pp":
                (v2["accuracy"] - v1["accuracy"]) * 100,

            "precision_pp":
                (v2["precision"] - v1["precision"]) * 100,

            "recall_pp":
                (v2["recall"] - v1["recall"]) * 100,

            "f1_pp":
                (v2["f1"] - v1["f1"]) * 100,

            "false_positive_change":
                v2["false_positive"] - v1["false_positive"],

            "false_negative_change":
                v2["false_negative"] - v1["false_negative"],
        },

        "targeted_challenge": {
            "accuracy_pp":
                (targeted_v2["accuracy"]
                 - targeted_v1["accuracy"]) * 100,

            "f1_pp":
                (targeted_v2["f1"]
                 - targeted_v1["f1"]) * 100,

            "specificity_pp":
                (targeted_v2["specificity"]
                 - targeted_v1["specificity"]) * 100,

            "false_positive_change":
                targeted_v2["fp"] - targeted_v1["fp"],

            "false_negative_change":
                targeted_v2["fn"] - targeted_v1["fn"],
        },

        "contrastive_challenge": {
            "accuracy_pp":
                (contrastive_v2["accuracy"]
                 - contrastive_v1["accuracy"]) * 100,

            "f1_pp":
                (contrastive_v2["f1"]
                 - contrastive_v1["f1"]) * 100,

            "specificity_pp":
                (contrastive_v2["specificity"]
                 - contrastive_v1["specificity"]) * 100,

            "false_positive_change":
                contrastive_v2["fp"]
                - contrastive_v1["fp"],
        },
    }

    # ============================================================
    # FINAL RESEARCH RECORD
    # ============================================================

    final_summary = {

        "project": "SmishSentinel",

        "final_model": "RoBERTa V2",

        "training": {
            "base_model": "roberta-base",
            "original_training_samples": 20898,
            "counterexample_samples_added": 32,
            "augmented_training_samples": 20930,
            "epochs": 2,
            "learning_rate": 2e-5,
            "max_length": 128,
            "fp16": True,
            "random_seed": 42,
        },

        "held_out_test": {
            "samples": TEST_SAMPLES,
            "legitimate_samples": 661,
            "smishing_samples": 3794,
            "metrics": v2,
        },

        "targeted_challenge": {
            "samples": TARGETED_SAMPLES,
            "v1": targeted_v1,
            "v2": targeted_v2,
            "interpretation":
                "Independent challenge designed around "
                "identified failure modes.",
        },

        "contrastive_challenge": {
            "samples": CONTRASTIVE_SAMPLES,
            "pairs": CONTRASTIVE_PAIRS,
            "v1": contrastive_v1,
            "v2": contrastive_v2,
            "v1_pair_consistency": "3/15",
            "v2_pair_consistency": "14/15",
            "decision_changes": 11,
            "improved": 11,
            "degraded": 0,
        },

        "v1_to_v2_changes": deltas,

        "research_conclusions": [
            "Counterexample augmentation improved robustness "
            "on targeted challenge cases.",

            "Contrastive evaluation showed substantially "
            "better discrimination between benign and malicious "
            "messages sharing similar notification vocabulary.",

            "Performance on the untouched held-out test set "
            "was maintained and slightly improved.",

            "Residual false positives remain, particularly "
            "for promotional and reward-related language.",

            "Held-out test performance represents performance "
            "on the constructed evaluation distribution and "
            "should not be interpreted as real-world deployment accuracy.",
        ],
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            final_summary,
            f,
            indent=2,
        )

    # ============================================================
    # PRINT
    # ============================================================

    print("\nFINAL MODEL")
    print("-----------")
    print("RoBERTa V2")

    print("\nHELD-OUT TEST")
    print("-------------")

    print(f"Samples    : {TEST_SAMPLES}")
    print(f"Accuracy   : {v2['accuracy']:.4%}")
    print(f"Precision  : {v2['precision']:.4%}")
    print(f"Recall     : {v2['recall']:.4%}")
    print(f"F1         : {v2['f1']:.4%}")
    print(f"Specificity: {v2['specificity']:.4%}")
    print(f"FP         : {v2['false_positive']}")
    print(f"FN         : {v2['false_negative']}")

    print("\nV1 -> V2 HELD-OUT CHANGE")
    print("------------------------")

    print(
        f"Accuracy : "
        f"{deltas['held_out_test']['accuracy_pp']:+.4f} pp"
    )

    print(
        f"Precision: "
        f"{deltas['held_out_test']['precision_pp']:+.4f} pp"
    )

    print(
        f"Recall   : "
        f"{deltas['held_out_test']['recall_pp']:+.4f} pp"
    )

    print(
        f"F1       : "
        f"{deltas['held_out_test']['f1_pp']:+.4f} pp"
    )

    print(
        f"FP change: "
        f"{deltas['held_out_test']['false_positive_change']:+d}"
    )

    print(
        f"FN change: "
        f"{deltas['held_out_test']['false_negative_change']:+d}"
    )

    print("\nTARGETED CHALLENGE")
    print("------------------")

    print(
        f"V1 Accuracy: "
        f"{targeted_v1['accuracy']:.2%}"
    )

    print(
        f"V2 Accuracy: "
        f"{targeted_v2['accuracy']:.2%}"
    )

    print(
        f"V1 FP: {targeted_v1['fp']}"
    )

    print(
        f"V2 FP: {targeted_v2['fp']}"
    )

    print(
        f"V1 FN: {targeted_v1['fn']}"
    )

    print(
        f"V2 FN: {targeted_v2['fn']}"
    )

    print("\nCONTRASTIVE CHALLENGE")
    print("---------------------")

    print(
        f"V1 Accuracy: "
        f"{contrastive_v1['accuracy']:.2%}"
    )

    print(
        f"V2 Accuracy: "
        f"{contrastive_v2['accuracy']:.2%}"
    )

    print(
        f"V1 Specificity: "
        f"{contrastive_v1['specificity']:.2%}"
    )

    print(
        f"V2 Specificity: "
        f"{contrastive_v2['specificity']:.2%}"
    )

    print(
        "Pair consistency: "
        "V1 3/15 -> V2 14/15"
    )

    print(
        "Decision changes: 11"
    )

    print(
        "Improved: 11"
    )

    print(
        "Degraded: 0"
    )

    print("\nFILES SAVED")
    print("-----------")
    print(OUTPUT_CSV)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()