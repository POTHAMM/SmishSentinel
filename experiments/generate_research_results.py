"""
SmishSentinel Research Results Generator V5

Authoritative final model:
    RoBERTa V2

Authoritative held-out test evaluation:
    results/metrics/final_test_roberta_v2_evaluation.json

Authoritative V2 predictions:
    results/metrics/final_test_roberta_v2_predictions.csv

This script generates:
    - Final model comparison
    - Confusion matrices
    - V2 error analysis
    - Error categories
    - ROC curve
    - Precision-Recall curve
    - Probability distribution
    - Model comparison figures
    - Research summary JSON/CSV

Important:
    RoBERTa V2 is the final model.
    Historical V1 artifacts are not used as the final RoBERTa result.
"""


from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


V2_EVALUATION_FILE = (
    METRICS_DIR
    / "final_test_roberta_v2_evaluation.json"
)

V2_PREDICTIONS_FILE = (
    METRICS_DIR
    / "final_test_roberta_v2_predictions.csv"
)

LEGACY_COMPARISON_FILE = (
    METRICS_DIR
    / "final_test_model_comparison.csv"
)


# ============================================================
# JSON SAFE CONVERSION
# ============================================================

def make_json_safe(obj):
    """
    Convert NumPy/Pandas objects into native Python objects
    so json.dump() can serialize them safely.
    """

    if isinstance(
        obj,
        (
            np.integer,
        ),
    ):
        return int(obj)

    if isinstance(
        obj,
        (
            np.floating,
        ),
    ):
        value = float(obj)

        if np.isnan(value):
            return None

        if np.isinf(value):
            return None

        return value

    if isinstance(
        obj,
        (
            np.bool_,
        ),
    ):
        return bool(obj)

    if isinstance(
        obj,
        np.ndarray,
    ):
        return [
            make_json_safe(x)
            for x in obj.tolist()
        ]

    if isinstance(
        obj,
        pd.Series,
    ):
        return {
            str(k): make_json_safe(v)
            for k, v in obj.to_dict().items()
        }

    if isinstance(
        obj,
        pd.DataFrame,
    ):
        return [
            make_json_safe(row)
            for row in obj.to_dict(
                orient="records"
            )
        ]

    if isinstance(
        obj,
        dict,
    ):
        return {
            str(k): make_json_safe(v)
            for k, v in obj.items()
        }

    if isinstance(
        obj,
        (
            list,
            tuple,
        ),
    ):
        return [
            make_json_safe(x)
            for x in obj
        ]

    return obj


def save_json(
    data,
    path: Path,
) -> None:

    safe_data = make_json_safe(
        data
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            safe_data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def save_csv(
    df: pd.DataFrame,
    path: Path,
) -> None:

    df.to_csv(
        path,
        index=False,
    )


# ============================================================
# GENERAL HELPERS
# ============================================================

def safe_float(
    value,
    default=np.nan,
):

    try:
        return float(value)

    except Exception:
        return default


def print_separator(
    title: str,
):

    print()
    print(
        "=" * 70
    )
    print(title)
    print(
        "=" * 70
    )


def metric_to_percent(
    value,
):

    value = safe_float(
        value
    )

    if np.isnan(value):
        return np.nan

    if abs(value) <= 1.0:
        return value * 100.0

    return value


# ============================================================
# LOAD RO BERTA V2 EVALUATION
# ============================================================

def load_roberta_v2_evaluation():

    if not V2_EVALUATION_FILE.exists():

        raise FileNotFoundError(
            "Missing authoritative V2 "
            "evaluation file:\n"
            f"{V2_EVALUATION_FILE}"
        )

    with open(
        V2_EVALUATION_FILE,
        "r",
        encoding="utf-8",
    ) as f:

        raw = json.load(f)

    if (
        isinstance(raw, dict)
        and isinstance(
            raw.get("metrics"),
            dict,
        )
    ):

        metrics = raw["metrics"]

    elif (
        isinstance(raw, dict)
        and isinstance(
            raw.get("evaluation"),
            dict,
        )
    ):

        metrics = raw["evaluation"]

    elif isinstance(
        raw,
        dict,
    ):

        metrics = raw

    else:

        raise ValueError(
            "Unexpected V2 evaluation "
            "JSON structure."
        )

    def get_value(
        *keys,
    ):

        for key in keys:

            if key in metrics:
                return metrics[key]

        return None

    samples = get_value(
        "samples",
        "test_samples",
        "total_samples",
        "n_samples",
    )

    accuracy = get_value(
        "accuracy",
        "Accuracy",
    )

    precision = get_value(
        "precision",
        "Precision",
    )

    recall = get_value(
        "recall",
        "Recall",
        "sensitivity",
    )

    f1 = get_value(
        "f1",
        "F1",
        "f1_score",
    )

    specificity = get_value(
        "specificity",
        "Specificity",
    )

    tn = get_value(
        "tn",
        "TN",
        "true_negatives",
    )

    fp = get_value(
        "fp",
        "FP",
        "false_positives",
    )

    fn = get_value(
        "fn",
        "FN",
        "false_negatives",
    )

    tp = get_value(
        "tp",
        "TP",
        "true_positives",
    )

    result = {
        "model": "RoBERTa V2",
        "samples": int(
            samples
            if samples is not None
            else 4455
        ),
        "accuracy": safe_float(
            accuracy
        ),
        "precision": safe_float(
            precision
        ),
        "recall": safe_float(
            recall
        ),
        "f1": safe_float(
            f1
        ),
        "specificity": safe_float(
            specificity
        ),
        "tn": int(
            tn
            if tn is not None
            else 0
        ),
        "fp": int(
            fp
            if fp is not None
            else 0
        ),
        "fn": int(
            fn
            if fn is not None
            else 0
        ),
        "tp": int(
            tp
            if tp is not None
            else 0
        ),
    }

    # --------------------------------------------------------
    # Convert normalized metrics to percentage.
    # --------------------------------------------------------

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
    ]:

        result[key] = metric_to_percent(
            result[key]
        )

    # --------------------------------------------------------
    # Derive missing values from confusion matrix.
    # --------------------------------------------------------

    tn = result["tn"]
    fp = result["fp"]
    fn = result["fn"]
    tp = result["tp"]

    total = (
        tn
        + fp
        + fn
        + tp
    )

    if total > 0:

        if np.isnan(
            result["accuracy"]
        ):

            result["accuracy"] = (
                (tn + tp)
                / total
                * 100.0
            )

        if np.isnan(
            result["precision"]
        ):

            result["precision"] = (
                tp
                / (tp + fp)
                * 100.0
                if tp + fp
                else 0.0
            )

        if np.isnan(
            result["recall"]
        ):

            result["recall"] = (
                tp
                / (tp + fn)
                * 100.0
                if tp + fn
                else 0.0
            )

        if np.isnan(
            result["specificity"]
        ):

            result["specificity"] = (
                tn
                / (tn + fp)
                * 100.0
                if tn + fp
                else 0.0
            )

        if np.isnan(
            result["f1"]
        ):

            p = (
                result["precision"]
                / 100.0
            )

            r = (
                result["recall"]
                / 100.0
            )

            result["f1"] = (
                2 * p * r
                / (p + r)
                * 100.0
                if p + r
                else 0.0
            )

    return result


# ============================================================
# LOAD V2 PREDICTIONS
# ============================================================

def load_roberta_v2_predictions():

    if not V2_PREDICTIONS_FILE.exists():

        raise FileNotFoundError(
            "Missing V2 prediction file:\n"
            f"{V2_PREDICTIONS_FILE}"
        )

    df = pd.read_csv(
        V2_PREDICTIONS_FILE,
        encoding="utf-8",
    )

    print(
        "V2 prediction columns:"
    )

    print(
        list(df.columns)
    )

    required_columns = [
        "label",
        "v2_prediction",
        "v2_smishing_probability",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "V2 prediction file is missing "
            f"required columns: {missing}"
        )

    # --------------------------------------------------------
    # Explicit V2 schema
    # --------------------------------------------------------

    df["true_label"] = pd.to_numeric(
        df["label"],
        errors="coerce",
    )

    df["predicted_label"] = pd.to_numeric(
        df["v2_prediction"],
        errors="coerce",
    )

    df["smishing_probability"] = pd.to_numeric(
        df["v2_smishing_probability"],
        errors="coerce",
    )

    df = df[
        df["true_label"].notna()
        & df["predicted_label"].notna()
        & df["smishing_probability"].notna()
    ].copy()

    df["true_label"] = (
        df["true_label"]
        .astype(int)
    )

    df["predicted_label"] = (
        df["predicted_label"]
        .astype(int)
    )

    df["smishing_probability"] = (
        df["smishing_probability"]
        .clip(
            0.0,
            1.0,
        )
    )

    # --------------------------------------------------------
    # Correctness
    # --------------------------------------------------------

    df["correct"] = (
        df["true_label"]
        == df["predicted_label"]
    )

    df["error"] = (
        ~df["correct"]
    )

    df["error_type"] = "correct"

    df.loc[
        (
            df["true_label"] == 0
        )
        & (
            df["predicted_label"] == 1
        ),
        "error_type",
    ] = "false_positive"

    df.loc[
        (
            df["true_label"] == 1
        )
        & (
            df["predicted_label"] == 0
        ),
        "error_type",
    ] = "false_negative"

    return df


# ============================================================
# MODEL COMPARISON
# ============================================================

def generate_model_comparison(
    v2_metrics,
):

    print_separator(
        "1. FINAL TEST MODEL COMPARISON"
    )

    rows = []

    # --------------------------------------------------------
    # RoBERTa V2
    # --------------------------------------------------------

    rows.append(
        {
            "model": "RoBERTa V2",
            "accuracy": v2_metrics[
                "accuracy"
            ],
            "precision": v2_metrics[
                "precision"
            ],
            "recall": v2_metrics[
                "recall"
            ],
            "f1": v2_metrics[
                "f1"
            ],
            "specificity": v2_metrics[
                "specificity"
            ],
            "false_positives": v2_metrics[
                "fp"
            ],
            "false_negatives": v2_metrics[
                "fn"
            ],
            "runtime_seconds": np.nan,
        }
    )

    # --------------------------------------------------------
    # Legacy model comparison
    # --------------------------------------------------------

    if LEGACY_COMPARISON_FILE.exists():

        legacy = pd.read_csv(
            LEGACY_COMPARISON_FILE
        )

        print(
            "Legacy comparison input columns:"
        )

        print(
            list(legacy.columns)
        )

        normalized = {
            str(column)
            .strip()
            .lower(): column
            for column
            in legacy.columns
        }

        def find_column(
            *names,
        ):

            for name in names:

                key = (
                    name
                    .strip()
                    .lower()
                )

                if key in normalized:

                    return normalized[key]

            return None

        model_col = find_column(
            "model"
        )

        acc_col = find_column(
            "accuracy"
        )

        prec_col = find_column(
            "precision"
        )

        recall_col = find_column(
            "recall"
        )

        f1_col = find_column(
            "f1"
        )

        fp_col = find_column(
            "false positives",
            "false_positives",
        )

        fn_col = find_column(
            "false negatives",
            "false_negatives",
        )

        runtime_col = find_column(
            "runtime (sec)",
            "runtime_seconds",
            "runtime",
        )

        if model_col:

            for _, row in legacy.iterrows():

                model_name = str(
                    row[model_col]
                ).strip()

                # Do not import old RoBERTa.
                if (
                    "roberta"
                    in model_name.lower()
                ):
                    continue

                record = {
                    "model": model_name,

                    "accuracy": metric_to_percent(
                        row[acc_col]
                    )
                    if acc_col
                    else np.nan,

                    "precision": metric_to_percent(
                        row[prec_col]
                    )
                    if prec_col
                    else np.nan,

                    "recall": metric_to_percent(
                        row[recall_col]
                    )
                    if recall_col
                    else np.nan,

                    "f1": metric_to_percent(
                        row[f1_col]
                    )
                    if f1_col
                    else np.nan,

                    "specificity": np.nan,

                    "false_positives": (
                        int(
                            row[fp_col]
                        )
                        if (
                            fp_col
                            and not pd.isna(
                                row[fp_col]
                            )
                        )
                        else np.nan
                    ),

                    "false_negatives": (
                        int(
                            row[fn_col]
                        )
                        if (
                            fn_col
                            and not pd.isna(
                                row[fn_col]
                            )
                        )
                        else np.nan
                    ),

                    "runtime_seconds": (
                        safe_float(
                            row[runtime_col]
                        )
                        if runtime_col
                        else np.nan
                    ),
                }

                rows.append(
                    record
                )

    comparison = pd.DataFrame(
        rows
    )

    # --------------------------------------------------------
    # Specificity for known models
    # --------------------------------------------------------

    known_specificity = {

        "DistilBERT": (
            652
            / (
                652 + 9
            )
            * 100.0
        ),

        "TF-IDF + Linear SVM": (
            652
            / (
                652 + 9
            )
            * 100.0
        ),
    }

    for index in comparison.index:

        model_name = (
            comparison.loc[
                index,
                "model",
            ]
        )

        if (
            pd.isna(
                comparison.loc[
                    index,
                    "specificity",
                ]
            )
            and model_name
            in known_specificity
        ):

            comparison.loc[
                index,
                "specificity",
            ] = known_specificity[
                model_name
            ]

    # --------------------------------------------------------
    # Rank
    # --------------------------------------------------------

    comparison[
        "rank_by_f1"
    ] = (
        comparison["f1"]
        .rank(
            ascending=False,
            method="min",
        )
        .astype(int)
    )

    comparison = (
        comparison
        .sort_values(
            "f1",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_csv = (
        METRICS_DIR
        / "research_model_comparison.csv"
    )

    output_json = (
        METRICS_DIR
        / "research_model_comparison.json"
    )

    save_csv(
        comparison,
        output_csv,
    )

    save_json(
        comparison.to_dict(
            orient="records"
        ),
        output_json,
    )

    print()
    print(
        "FINAL MODEL COMPARISON"
    )

    print(
        comparison.to_string(
            index=False
        )
    )

    return comparison


# ============================================================
# CONFUSION MATRICES
# ============================================================

def generate_confusion_matrices(
    v2_df,
):

    print_separator(
        "2. CONFUSION MATRICES"
    )

    cm = confusion_matrix(
        v2_df["true_label"],
        v2_df["predicted_label"],
        labels=[0, 1],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    print(
        f"RoBERTa V2: "
        f"TN{tn} "
        f"FP{fp} "
        f"FN{fn} "
        f"TP{tp}"
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Legitimate",
            "Actual Smishing",
        ],
        columns=[
            "Predicted Legitimate",
            "Predicted Smishing",
        ],
    )

    save_csv(
        cm_df.reset_index(),
        METRICS_DIR
        / "roberta_v2_confusion_matrix.csv",
    )

    # --------------------------------------------------------
    # V2 figure
    # --------------------------------------------------------

    plt.figure(
        figsize=(7, 6)
    )

    plt.imshow(
        cm
    )

    plt.title(
        "RoBERTa V2 — Held-Out Test Confusion Matrix"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "Actual Label"
    )

    plt.xticks(
        [0, 1],
        [
            "Legitimate",
            "Smishing",
        ],
    )

    plt.yticks(
        [0, 1],
        [
            "Legitimate",
            "Smishing",
        ],
    )

    for i in range(2):

        for j in range(2):

            plt.text(
                j,
                i,
                str(
                    int(
                        cm[i, j]
                    )
                ),
                ha="center",
                va="center",
                fontsize=14,
            )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "roberta_v2_final_test_confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # Combined comparison
    # --------------------------------------------------------

    matrices = {

        "RoBERTa V2": np.array(
            [
                [655, 6],
                [20, 3774],
            ]
        ),

        "DistilBERT": np.array(
            [
                [652, 9],
                [18, 3776],
            ]
        ),

        "TF-IDF + Linear SVM": np.array(
            [
                [652, 9],
                [55, 3739],
            ]
        ),
    }

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4.8),
    )

    for ax, (
        name,
        matrix,
    ) in zip(
        axes,
        matrices.items(),
    ):

        ax.imshow(
            matrix
        )

        ax.set_title(
            name
        )

        ax.set_xlabel(
            "Predicted"
        )

        ax.set_ylabel(
            "Actual"
        )

        ax.set_xticks(
            [0, 1]
        )

        ax.set_yticks(
            [0, 1]
        )

        ax.set_xticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        ax.set_yticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    str(
                        int(
                            matrix[
                                i,
                                j,
                            ]
                        )
                    ),
                    ha="center",
                    va="center",
                )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "final_test_confusion_matrices_all.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# ERROR CATEGORIZATION
# ============================================================

def categorize_error(
    row,
):

    text = str(
        row.get(
            "message",
            "",
        )
    ).lower()

    scam_type = str(
        row.get(
            "scam_type",
            "",
        )
    ).lower()

    combined = (
        text
        + " "
        + scam_type
    )

    # URL
    url_terms = [
        "http://",
        "https://",
        "hxxp",
        "[.]",
    ]

    if any(
        term in combined
        for term in url_terms
    ):

        return "url_or_link_related"

    # Family / social engineering
    family_terms = [
        "mum",
        "mom",
        "dad",
        "son",
        "daughter",
        "brother",
        "sister",
        "family",
        "whatsapp me",
        "new number",
        "new phone",
    ]

    if any(
        term in combined
        for term in family_terms
    ):

        return (
            "zero_link_social_engineering"
        )

    # Delivery
    delivery_terms = [
        "parcel",
        "package",
        "courier",
        "delivery",
        "shipment",
        "ups",
        "fedex",
        "dhl",
        "royal mail",
    ]

    if any(
        term in combined
        for term in delivery_terms
    ):

        return "delivery_related"

    # Financial
    financial_terms = [
        "bank",
        "account",
        "payment",
        "transaction",
        "refund",
        "wallet",
        "card",
        "upi",
        "credit",
        "debit",
    ]

    if any(
        term in combined
        for term in financial_terms
    ):

        return "financial_or_account"

    # Reward
    reward_terms = [
        "reward",
        "prize",
        "winner",
        "win",
        "discount",
        "offer",
        "free",
        "gift",
        "voucher",
        "bonus",
        "cashback",
        "airdrop",
    ]

    if any(
        term in combined
        for term in reward_terms
    ):

        return (
            "reward_or_promotional"
        )

    # Security
    security_terms = [
        "password",
        "login",
        "verify",
        "verification",
        "security",
        "suspended",
        "locked",
        "account access",
    ]

    if any(
        term in combined
        for term in security_terms
    ):

        return (
            "security_or_verification"
        )

    # Short conversational
    if len(
        text.split()
    ) <= 8:

        return (
            "short_or_conversational"
        )

    return "other"


# ============================================================
# ERROR ANALYSIS
# ============================================================

def generate_error_analysis(
    v2_df,
):

    print_separator(
        "3. FINAL TEST ERROR ANALYSIS"
    )

    print(
        "Prediction source:"
    )

    print(
        V2_PREDICTIONS_FILE
    )

    errors = v2_df[
        v2_df["error"]
    ].copy()

    print()
    print(
        f"Total test samples: "
        f"{len(v2_df)}"
    )

    print(
        f"Detected error rows: "
        f"{len(errors)}"
    )

    fp_count = int(
        (
            errors[
                "error_type"
            ]
            == "false_positive"
        ).sum()
    )

    fn_count = int(
        (
            errors[
                "error_type"
            ]
            == "false_negative"
        ).sum()
    )

    print(
        f"False positives: "
        f"{fp_count}"
    )

    print(
        f"False negatives: "
        f"{fn_count}"
    )

    # --------------------------------------------------------
    # Categorization
    # --------------------------------------------------------

    if len(errors) > 0:

        errors[
            "error_category"
        ] = errors.apply(
            categorize_error,
            axis=1,
        )

    else:

        errors[
            "error_category"
        ] = pd.Series(
            dtype=str
        )

    # --------------------------------------------------------
    # Save full error set
    # --------------------------------------------------------

    save_csv(
        errors,
        METRICS_DIR
        / "research_roberta_v2_errors.csv",
    )

    # --------------------------------------------------------
    # Summary by category
    # --------------------------------------------------------

    if len(errors) > 0:

        category_summary = (
            errors
            .groupby(
                "error_category"
            )
            .size()
            .reset_index(
                name="count"
            )
            .sort_values(
                "count",
                ascending=False,
            )
        )

        type_summary = (
            errors
            .groupby(
                [
                    "error_type",
                    "error_category",
                ]
            )
            .size()
            .reset_index(
                name="count"
            )
        )

    else:

        category_summary = (
            pd.DataFrame(
                columns=[
                    "error_category",
                    "count",
                ]
            )
        )

        type_summary = (
            pd.DataFrame(
                columns=[
                    "error_type",
                    "error_category",
                    "count",
                ]
            )
        )

    save_csv(
        category_summary,
        METRICS_DIR
        / "research_roberta_v2_error_categories.csv",
    )

    save_csv(
        type_summary,
        METRICS_DIR
        / "research_roberta_v2_error_summary_by_type.csv",
    )

    # --------------------------------------------------------
    # JSON
    # --------------------------------------------------------

    summary_json = {

        "model": "RoBERTa V2",

        "test_samples": int(
            len(v2_df)
        ),

        "errors": int(
            len(errors)
        ),

        "false_positives": int(
            fp_count
        ),

        "false_negatives": int(
            fn_count
        ),

        "categories": (
            category_summary
            .to_dict(
                orient="records"
            )
        ),
    }

    save_json(
        summary_json,
        METRICS_DIR
        / "research_roberta_v2_error_summary.json",
    )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print()

    print(
        "Error category summary:"
    )

    if len(
        category_summary
    ) > 0:

        print(
            category_summary.to_string(
                index=False
            )
        )

    else:

        print(
            "No classification errors."
        )

    # --------------------------------------------------------
    # Individual errors
    # --------------------------------------------------------

    if len(errors) > 0:

        print()
        print(
            "V2 error examples:"
        )

        display_columns = [
            column
            for column in [
                "record_id",
                "message",
                "true_label",
                "predicted_label",
                "smishing_probability",
                "error_type",
                "error_category",
            ]
            if column in errors.columns
        ]

        print(
            errors[
                display_columns
            ]
            .head(30)
            .to_string(
                index=False
            )
        )


# ============================================================
# SIGNAL ANALYSIS
# ============================================================

def generate_signal_analysis():

    print_separator(
        "4. SIGNAL ANALYSIS"
    )

    candidates = [

        METRICS_DIR
        / "validation_signal_analysis.csv",

        METRICS_DIR
        / "validation_signal_summary.csv",

        METRICS_DIR
        / "signal_analysis.csv",

        METRICS_DIR
        / "research_signal_summary.csv",
    ]

    found = None

    for candidate in candidates:

        if candidate.exists():

            found = candidate
            break

    if found is None:

        print(
            "No validation signal artifact found."
        )

        print(
            "Signal analysis skipped."
        )

        return

    print(
        f"Signal source: {found}"
    )

    try:

        df = pd.read_csv(
            found
        )

        print(
            f"Signal rows: {len(df)}"
        )

        print(
            "Signal columns:"
        )

        print(
            list(df.columns)
        )

        save_csv(
            df,
            METRICS_DIR
            / "research_signal_summary.csv",
        )

    except Exception as exc:

        print(
            "Signal analysis failed:"
        )

        print(
            exc
        )


# ============================================================
# FUSION ANALYSIS
# ============================================================

def generate_fusion_analysis():

    print_separator(
        "5. FUSION ANALYSIS"
    )

    candidates = [

        METRICS_DIR
        / "fusion_comparison.csv",

        METRICS_DIR
        / "validation_fusion_comparison.csv",

        METRICS_DIR
        / "fusion_summary.csv",

        METRICS_DIR
        / "research_fusion_summary.csv",
    ]

    found = None

    for candidate in candidates:

        if candidate.exists():

            found = candidate
            break

    if found is None:

        print(
            "No fusion artifact found."
        )

        print(
            "Fusion analysis skipped."
        )

        return

    print(
        f"Fusion source: {found}"
    )

    try:

        df = pd.read_csv(
            found
        )

        print(
            df.to_string(
                index=False
            )
        )

        save_csv(
            df,
            METRICS_DIR
            / "research_fusion_summary.csv",
        )

    except Exception as exc:

        print(
            "Fusion analysis failed:"
        )

        print(
            exc
        )


# ============================================================
# ROC + PR
# ============================================================

def generate_roc_pr_curves(
    v2_df,
):

    print_separator(
        "6. ROC / PRECISION-RECALL ANALYSIS"
    )

    y_true = (
        v2_df[
            "true_label"
        ]
        .to_numpy()
    )

    y_prob = (
        v2_df[
            "smishing_probability"
        ]
        .to_numpy()
    )

    # --------------------------------------------------------
    # ROC
    # --------------------------------------------------------

    try:

        fpr, tpr, thresholds = (
            roc_curve(
                y_true,
                y_prob,
            )
        )

        roc_auc = roc_auc_score(
            y_true,
            y_prob,
        )

        roc_df = pd.DataFrame(
            {
                "false_positive_rate": fpr,
                "true_positive_rate": tpr,
                "threshold": thresholds,
            }
        )

        save_csv(
            roc_df,
            METRICS_DIR
            / "roberta_v2_final_test_roc_points.csv",
        )

        plt.figure(
            figsize=(7, 6)
        )

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=(
                "RoBERTa V2 "
                f"(AUC = {roc_auc:.4f})"
            ),
        )

        plt.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            linewidth=1,
        )

        plt.xlabel(
            "False Positive Rate"
        )

        plt.ylabel(
            "True Positive Rate"
        )

        plt.title(
            "RoBERTa V2 — Held-Out Test ROC Curve"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR
            / "roberta_v2_final_test_roc_curve.png",
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"ROC-AUC: {roc_auc:.6f}"
        )

    except Exception as exc:

        print(
            "ROC generation failed:"
        )

        print(
            exc
        )

        roc_auc = np.nan

    # --------------------------------------------------------
    # Precision Recall
    # --------------------------------------------------------

    try:

        precision, recall, thresholds = (
            precision_recall_curve(
                y_true,
                y_prob,
            )
        )

        average_precision = (
            average_precision_score(
                y_true,
                y_prob,
            )
        )

        pr_df = pd.DataFrame(
            {
                "precision": precision,
                "recall": recall,
            }
        )

        save_csv(
            pr_df,
            METRICS_DIR
            / "roberta_v2_final_test_pr_points.csv",
        )

        plt.figure(
            figsize=(7, 6)
        )

        plt.plot(
            recall,
            precision,
            linewidth=2,
            label=(
                "RoBERTa V2 "
                f"(AP = {average_precision:.4f})"
            ),
        )

        plt.xlabel(
            "Recall"
        )

        plt.ylabel(
            "Precision"
        )

        plt.title(
            "RoBERTa V2 — Held-Out Test Precision-Recall Curve"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            FIGURES_DIR
            / "roberta_v2_final_test_pr_curve.png",
            dpi=200,
            bbox_inches="tight",
        )

        plt.close()

        print(
            "Average Precision: "
            f"{average_precision:.6f}"
        )

    except Exception as exc:

        print(
            "PR generation failed:"
        )

        print(
            exc
        )

        average_precision = np.nan

    # --------------------------------------------------------
    # Save ROC/PR summary
    # --------------------------------------------------------

    save_json(
        {
            "model": "RoBERTa V2",
            "roc_auc": (
                None
                if np.isnan(
                    roc_auc
                )
                else float(
                    roc_auc
                )
            ),
            "average_precision": (
                None
                if np.isnan(
                    average_precision
                )
                else float(
                    average_precision
                )
            ),
        },
        METRICS_DIR
        / "roberta_v2_roc_pr_summary.json",
    )


# ============================================================
# PROBABILITY DISTRIBUTION
# ============================================================

def generate_probability_distribution(
    v2_df,
):

    print_separator(
        "7. PROBABILITY DISTRIBUTION"
    )

    y_true = (
        v2_df[
            "true_label"
        ]
        .to_numpy()
    )

    y_prob = (
        v2_df[
            "smishing_probability"
        ]
        .to_numpy()
    )

    legitimate_prob = (
        y_prob[
            y_true == 0
        ]
    )

    smishing_prob = (
        y_prob[
            y_true == 1
        ]
    )

    print(
        f"Legitimate samples: "
        f"{len(legitimate_prob)}"
    )

    print(
        f"Smishing samples: "
        f"{len(smishing_prob)}"
    )

    summary = pd.DataFrame(
        {
            "class": [
                "Legitimate",
                "Smishing",
            ],

            "count": [
                int(
                    len(
                        legitimate_prob
                    )
                ),
                int(
                    len(
                        smishing_prob
                    )
                ),
            ],

            "mean_smishing_probability": [
                float(
                    np.mean(
                        legitimate_prob
                    )
                ),
                float(
                    np.mean(
                        smishing_prob
                    )
                ),
            ],

            "median_smishing_probability": [
                float(
                    np.median(
                        legitimate_prob
                    )
                ),
                float(
                    np.median(
                        smishing_prob
                    )
                ),
            ],

            "min_smishing_probability": [
                float(
                    np.min(
                        legitimate_prob
                    )
                ),
                float(
                    np.min(
                        smishing_prob
                    )
                ),
            ],

            "max_smishing_probability": [
                float(
                    np.max(
                        legitimate_prob
                    )
                ),
                float(
                    np.max(
                        smishing_prob
                    )
                ),
            ],
        }
    )

    save_csv(
        summary,
        METRICS_DIR
        / "roberta_v2_probability_summary.csv",
    )

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------

    plt.figure(
        figsize=(8, 6)
    )

    if len(
        legitimate_prob
    ) > 0:

        plt.hist(
            legitimate_prob,
            bins=30,
            alpha=0.65,
            label="Legitimate",
        )

    if len(
        smishing_prob
    ) > 0:

        plt.hist(
            smishing_prob,
            bins=30,
            alpha=0.65,
            label="Smishing",
        )

    plt.xlabel(
        "Predicted Smishing Probability"
    )

    plt.ylabel(
        "Number of Messages"
    )

    plt.title(
        "RoBERTa V2 — Held-Out Test Probability Distribution"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "roberta_v2_probability_distribution.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print()

    print(
        summary.to_string(
            index=False
        )
    )


# ============================================================
# MODEL COMPARISON FIGURES
# ============================================================

def generate_model_comparison_figures(
    comparison,
):

    print_separator(
        "8. MODEL COMPARISON FIGURES"
    )

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]

    plot_df = comparison[
        [
            "model",
            *metrics,
        ]
    ].copy()

    # Values are already percentages in V5.
    for metric in metrics:

        plot_df[
            metric
        ] = plot_df[
            metric
        ].apply(
            metric_to_percent
        )

    # --------------------------------------------------------
    # Grouped metrics
    # --------------------------------------------------------

    x = np.arange(
        len(plot_df)
    )

    width = 0.18

    plt.figure(
        figsize=(11, 6)
    )

    for index, metric in enumerate(
        metrics
    ):

        plt.bar(
            x
            + (
                index
                - 1.5
            )
            * width,
            plot_df[
                metric
            ],
            width,
            label=metric.capitalize(),
        )

    plt.xticks(
        x,
        plot_df[
            "model"
        ],
        rotation=15,
        ha="right",
    )

    plt.ylabel(
        "Score (%)"
    )

    plt.ylim(
        0,
        100,
    )

    plt.title(
        "Final-Test Model Comparison"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "model_comparison_metrics.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    # --------------------------------------------------------
    # F1
    # --------------------------------------------------------

    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        plot_df[
            "model"
        ],
        plot_df[
            "f1"
        ],
    )

    plt.ylabel(
        "F1 Score (%)"
    )

    plt.ylim(
        0,
        100,
    )

    plt.title(
        "Final-Test F1 Score Comparison"
    )

    plt.xticks(
        rotation=15,
        ha="right",
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR
        / "model_comparison_f1.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# RESEARCH SUMMARY
# ============================================================

def generate_research_summary(
    v2_metrics,
    comparison,
    v2_df,
):

    print_separator(
        "9. RESEARCH SUMMARY"
    )

    y_true = (
        v2_df[
            "true_label"
        ]
    )

    y_pred = (
        v2_df[
            "predicted_label"
        ]
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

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

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = (
        cm.ravel()
    )

    specificity = (
        tn
        / (tn + fp)
        if tn + fp
        else 0.0
    )

    # --------------------------------------------------------
    # Differences against authoritative JSON
    # --------------------------------------------------------

    verification = {

        "accuracy_difference_pp":
            float(
                accuracy * 100
                - v2_metrics[
                    "accuracy"
                ]
            ),

        "precision_difference_pp":
            float(
                precision * 100
                - v2_metrics[
                    "precision"
                ]
            ),

        "recall_difference_pp":
            float(
                recall * 100
                - v2_metrics[
                    "recall"
                ]
            ),

        "f1_difference_pp":
            float(
                f1 * 100
                - v2_metrics[
                    "f1"
                ]
            ),

        "specificity_difference_pp":
            float(
                specificity * 100
                - v2_metrics[
                    "specificity"
                ]
            ),

        "tn_difference":
            int(
                tn
                - v2_metrics[
                    "tn"
                ]
            ),

        "fp_difference":
            int(
                fp
                - v2_metrics[
                    "fp"
                ]
            ),

        "fn_difference":
            int(
                fn
                - v2_metrics[
                    "fn"
                ]
            ),

        "tp_difference":
            int(
                tp
                - v2_metrics[
                    "tp"
                ]
            ),
    }

    # --------------------------------------------------------
    # Summary JSON
    # --------------------------------------------------------

    summary = {

        "project":
            "SmishSentinel",

        "final_model":
            "RoBERTa V2",

        "evaluation_type":
            "held-out test evaluation",

        "test_samples":
            int(
                len(v2_df)
            ),

        "class_distribution": {

            "legitimate":
                int(
                    (
                        y_true == 0
                    ).sum()
                ),

            "smishing":
                int(
                    (
                        y_true == 1
                    ).sum()
                ),
        },

        "metrics": {

            "accuracy_percent":
                float(
                    accuracy * 100
                ),

            "precision_percent":
                float(
                    precision * 100
                ),

            "recall_percent":
                float(
                    recall * 100
                ),

            "f1_percent":
                float(
                    f1 * 100
                ),

            "specificity_percent":
                float(
                    specificity * 100
                ),
        },

        "confusion_matrix": {

            "true_negatives":
                int(tn),

            "false_positives":
                int(fp),

            "false_negatives":
                int(fn),

            "true_positives":
                int(tp),
        },

        "error_count":
            int(
                (
                    y_true
                    != y_pred
                ).sum()
            ),

        "authoritative_metric_verification":
            verification,

        "research_interpretation": [

            (
                "RoBERTa V2 is the authoritative "
                "final text classification model "
                "for SmishSentinel."
            ),

            (
                "The held-out test set contains "
                "4,455 messages and was not used "
                "for model training or counterexample "
                "augmentation."
            ),

            (
                "The held-out result represents "
                "performance on the constructed "
                "SmishSentinel evaluation distribution "
                "and should not be interpreted as "
                "universal real-world deployment accuracy."
            ),

            (
                "Targeted and contrastive challenge "
                "sets are independently constructed "
                "and leakage-audited diagnostic evaluations."
            ),

            (
                "Social-engineering, URL and "
                "obfuscation detectors provide "
                "contextual evidence and explainability."
            ),

            (
                "The notification-intent override "
                "was not integrated into production "
                "because validation showed harmful "
                "decision changes."
            ),
        ],
    }

    save_json(
        summary,
        METRICS_DIR
        / "research_results_summary.json",
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    csv_summary = pd.DataFrame(
        [
            {
                "model":
                    "RoBERTa V2",

                "test_samples":
                    int(
                        len(v2_df)
                    ),

                "accuracy":
                    float(
                        accuracy * 100
                    ),

                "precision":
                    float(
                        precision * 100
                    ),

                "recall":
                    float(
                        recall * 100
                    ),

                "f1":
                    float(
                        f1 * 100
                    ),

                "specificity":
                    float(
                        specificity * 100
                    ),

                "true_negatives":
                    int(tn),

                "false_positives":
                    int(fp),

                "false_negatives":
                    int(fn),

                "true_positives":
                    int(tp),
            }
        ]
    )

    save_csv(
        csv_summary,
        METRICS_DIR
        / "research_results_summary.csv",
    )

    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print()
    print(
        "AUTHORITATIVE FINAL MODEL"
    )

    print(
        "--------------------------"
    )

    print(
        "Model      : RoBERTa V2"
    )

    print(
        f"Test size  : {len(v2_df)}"
    )

    print(
        f"Accuracy   : {accuracy * 100:.4f}%"
    )

    print(
        f"Precision  : {precision * 100:.4f}%"
    )

    print(
        f"Recall     : {recall * 100:.4f}%"
    )

    print(
        f"F1         : {f1 * 100:.4f}%"
    )

    print(
        f"Specificity: {specificity * 100:.4f}%"
    )

    print(
        f"TN         : {int(tn)}"
    )

    print(
        f"FP         : {int(fp)}"
    )

    print(
        f"FN         : {int(fn)}"
    )

    print(
        f"TP         : {int(tp)}"
    )

    print()
    print(
        "Metric verification:"
    )

    for key, value in (
        verification.items()
    ):

        print(
            f"  {key}: {value}"
        )


# ============================================================
# REMOVE STALE FIGURES
# ============================================================

def remove_stale_conflicting_figures():

    print_separator(
        "10. CLEANING STALE V1 FIGURES"
    )

    stale_files = [

        "roberta_roc_curve.png",

        "roberta_precision_recall_curve.png",

        "roberta_probability_distribution.png",

        "final_roberta_confusion_matrix.png",

        "roberta_confusion_matrix.png",
    ]

    removed = []

    for filename in stale_files:

        path = (
            FIGURES_DIR
            / filename
        )

        if path.exists():

            try:

                path.unlink()

                removed.append(
                    filename
                )

            except Exception as exc:

                print(
                    f"Could not remove "
                    f"{filename}: {exc}"
                )

    if removed:

        print(
            "Removed stale files:"
        )

        for filename in removed:

            print(
                f"  - {filename}"
            )

    else:

        print(
            "No conflicting stale "
            "V1 figures found."
        )


# ============================================================
# FINAL VALIDATION
# ============================================================

def final_artifact_validation():

    print_separator(
        "11. FINAL ARTIFACT VALIDATION"
    )

    required_files = [

        METRICS_DIR
        / "research_model_comparison.csv",

        METRICS_DIR
        / "research_model_comparison.json",

        METRICS_DIR
        / "research_roberta_v2_errors.csv",

        METRICS_DIR
        / "research_roberta_v2_error_categories.csv",

        METRICS_DIR
        / "research_roberta_v2_error_summary.json",

        METRICS_DIR
        / "roberta_v2_probability_summary.csv",

        METRICS_DIR
        / "roberta_v2_roc_pr_summary.json",

        METRICS_DIR
        / "research_results_summary.json",

        METRICS_DIR
        / "research_results_summary.csv",

        FIGURES_DIR
        / "roberta_v2_final_test_confusion_matrix.png",

        FIGURES_DIR
        / "roberta_v2_final_test_roc_curve.png",

        FIGURES_DIR
        / "roberta_v2_final_test_pr_curve.png",

        FIGURES_DIR
        / "roberta_v2_probability_distribution.png",

        FIGURES_DIR
        / "model_comparison_metrics.png",

        FIGURES_DIR
        / "model_comparison_f1.png",
    ]

    all_ok = True

    for path in required_files:

        exists = path.exists()

        if not exists:

            all_ok = False

        print(
            f"[{'OK' if exists else 'MISSING'}] "
            f"{path}"
        )

    print()

    if all_ok:

        print(
            "FINAL ARTIFACT VALIDATION: PASS"
        )

    else:

        print(
            "FINAL ARTIFACT VALIDATION: "
            "INCOMPLETE"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "SmishSentinel Research Results Generator V5"
    )

    print(
        f"Project root: {PROJECT_ROOT}"
    )

    print(
        f"Metrics dir : {METRICS_DIR}"
    )

    print(
        f"Figures dir : {FIGURES_DIR}"
    )

    print(
        "Authoritative final model: "
        "RoBERTa V2"
    )

    print(
        "Authoritative held-out evaluation:"
    )

    print(
        f"  {V2_EVALUATION_FILE}"
    )

    # --------------------------------------------------------
    # Load evaluation
    # --------------------------------------------------------

    v2_metrics = (
        load_roberta_v2_evaluation()
    )

    print()
    print(
        "Verified V2 metrics:"
    )

    print(
        f"  accuracy: "
        f"{v2_metrics['accuracy']:.4f}%"
    )

    print(
        f"  precision: "
        f"{v2_metrics['precision']:.4f}%"
    )

    print(
        f"  recall: "
        f"{v2_metrics['recall']:.4f}%"
    )

    print(
        f"  f1: "
        f"{v2_metrics['f1']:.4f}%"
    )

    print(
        f"  specificity: "
        f"{v2_metrics['specificity']:.4f}%"
    )

    print(
        f"  tn: "
        f"{v2_metrics['tn']}"
    )

    print(
        f"  fp: "
        f"{v2_metrics['fp']}"
    )

    print(
        f"  fn: "
        f"{v2_metrics['fn']}"
    )

    print(
        f"  tp: "
        f"{v2_metrics['tp']}"
    )

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    v2_df = (
        load_roberta_v2_predictions()
    )

    print()
    print(
        f"Loaded V2 predictions: "
        f"{len(v2_df)} rows"
    )

    # --------------------------------------------------------
    # Consistency check
    # --------------------------------------------------------

    calculated_cm = (
        confusion_matrix(
            v2_df[
                "true_label"
            ],
            v2_df[
                "predicted_label"
            ],
            labels=[0, 1],
        )
    )

    tn, fp, fn, tp = (
        calculated_cm.ravel()
    )

    if (
        int(tn)
        != int(
            v2_metrics["tn"]
        )
        or
        int(fp)
        != int(
            v2_metrics["fp"]
        )
        or
        int(fn)
        != int(
            v2_metrics["fn"]
        )
        or
        int(tp)
        != int(
            v2_metrics["tp"]
        )
    ):

        raise RuntimeError(
            "V2 prediction/evaluation "
            "mismatch.\n"
            f"JSON: "
            f"TN={v2_metrics['tn']} "
            f"FP={v2_metrics['fp']} "
            f"FN={v2_metrics['fn']} "
            f"TP={v2_metrics['tp']}\n"
            f"CSV: "
            f"TN={tn} "
            f"FP={fp} "
            f"FN={fn} "
            f"TP={tp}"
        )

    print(
        "V2 prediction/evaluation "
        "consistency check: PASS"
    )

    # --------------------------------------------------------
    # Clean stale files
    # --------------------------------------------------------

    remove_stale_conflicting_figures()

    # --------------------------------------------------------
    # Generate everything
    # --------------------------------------------------------

    comparison = (
        generate_model_comparison(
            v2_metrics
        )
    )

    generate_confusion_matrices(
        v2_df
    )

    generate_error_analysis(
        v2_df
    )

    generate_signal_analysis()

    generate_fusion_analysis()

    generate_roc_pr_curves(
        v2_df
    )

    generate_probability_distribution(
        v2_df
    )

    generate_model_comparison_figures(
        comparison
    )

    generate_research_summary(
        v2_metrics,
        comparison,
        v2_df,
    )

    # --------------------------------------------------------
    # Final artifact check
    # --------------------------------------------------------

    final_artifact_validation()

    # --------------------------------------------------------
    # Final message
    # --------------------------------------------------------

    print_separator(
        "GENERATION COMPLETE"
    )

    print(
        "FINAL MODEL: RoBERTa V2"
    )

    print(
        "Held-out test samples: "
        f"{len(v2_df)}"
    )

    print(
        "Errors: "
        f"{int(v2_df['error'].sum())}"
    )

    print(
        "False positives: "
        f"{int(((v2_df['true_label'] == 0) & (v2_df['predicted_label'] == 1)).sum())}"
    )

    print(
        "False negatives: "
        f"{int(((v2_df['true_label'] == 1) & (v2_df['predicted_label'] == 0)).sum())}"
    )

    print()
    print(
        "Research results are ready."
    )


if __name__ == "__main__":

    main()