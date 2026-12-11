from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.preprocessing.normalizer import normalize_message
from app.detectors.social_engineering import analyze_social_engineering
from app.detectors.url_detector import analyze_urls


TEST_FILE = ROOT / "datasets" / "processed" / "final_test.csv"

PREDICTION_FILE = (
    ROOT
    / "results"
    / "metrics"
    / "final_test_roberta_v2_predictions.csv"
)

OUTPUT_FILE = (
    ROOT
    / "results"
    / "metrics"
    / "v2_full_pipeline_test_error_analysis.csv"
)


def main():

    print("=" * 80)
    print("SmishSentinel - V2 Held-Out Test Full-Pipeline Error Analysis")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Load files
    # ------------------------------------------------------------------

    test = pd.read_csv(TEST_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)

    print(f"\nTest samples       : {len(test)}")
    print(f"Prediction samples : {len(predictions)}")

    if len(test) != len(predictions):
        raise ValueError(
            "Test and prediction files contain different numbers of rows."
        )

    # ------------------------------------------------------------------
    # Verify message alignment
    # ------------------------------------------------------------------

    if "message" in predictions.columns:

        if not test["message"].equals(predictions["message"]):
            raise ValueError(
                "Test messages and prediction messages are not aligned."
            )

    # ------------------------------------------------------------------
    # Verify prediction schema
    # ------------------------------------------------------------------

    required_columns = {
        "v2_prediction",
        "v2_smishing_probability",
    }

    missing = required_columns - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Prediction file is missing columns: {sorted(missing)}"
        )

    # ------------------------------------------------------------------
    # Identify errors
    # ------------------------------------------------------------------

    labels = test["label"].astype(int)

    predicted = predictions["v2_prediction"].astype(int)

    errors = labels != predicted

    fp_mask = (labels == 0) & (predicted == 1)
    fn_mask = (labels == 1) & (predicted == 0)

    print("\n" + "=" * 80)
    print("TEXT MODEL")
    print("=" * 80)

    print(f"Total errors   : {int(errors.sum())}")
    print(f"False positives: {int(fp_mask.sum())}")
    print(f"False negatives: {int(fn_mask.sum())}")

    # ------------------------------------------------------------------
    # Analyze errors through auxiliary pipeline
    # ------------------------------------------------------------------

    rows = []

    for idx in test.index[errors]:

        message = str(test.loc[idx, "message"])

        true_label = int(labels.loc[idx])

        predicted_label = int(predicted.loc[idx])

        probability = float(
            predictions.loc[idx, "v2_smishing_probability"]
        )

        # --------------------------------------------------------------
        # Normalization
        # --------------------------------------------------------------

        preprocessing = normalize_message(message)

        normalized_text = preprocessing["normalized_text"]

        # --------------------------------------------------------------
        # Social-engineering analysis
        # --------------------------------------------------------------

        social = analyze_social_engineering(
            normalized_text
        )

        social_score = float(
            social.get("risk_score", 0.0)
        )

        social_signals = social.get(
            "signals",
            []
        )

        # --------------------------------------------------------------
        # URL analysis
        # --------------------------------------------------------------

        detected_urls = list(
            preprocessing.get("urls", [])
        )

        reconstructed_urls = list(
            preprocessing.get("reconstructed_urls", [])
        )

        all_urls = list(
            dict.fromkeys(
                detected_urls + reconstructed_urls
            )
        )

        url_result = analyze_urls(all_urls)

        url_score = float(
            url_result.get("risk_score", 0.0)
        )

        url_signals = url_result.get(
            "signals",
            []
        )

        # --------------------------------------------------------------
        # Obfuscation
        # --------------------------------------------------------------

        obfuscation = bool(
            preprocessing.get(
                "obfuscation_detected",
                False,
            )
        )

        # --------------------------------------------------------------
        # Auxiliary risk
        # --------------------------------------------------------------

        auxiliary_risk = max(
            social_score,
            url_score,
            1.0 if obfuscation else 0.0,
        )

        # --------------------------------------------------------------
        # Error type
        # --------------------------------------------------------------

        if true_label == 0 and predicted_label == 1:

            error_type = "false_positive"

        elif true_label == 1 and predicted_label == 0:

            error_type = "false_negative"

        else:

            error_type = "unknown"

        # --------------------------------------------------------------
        # Correction analysis
        # --------------------------------------------------------------

        if error_type == "false_positive":

            if auxiliary_risk < 0.20:

                correction = (
                    "FP_candidate_low_auxiliary_support"
                )

            else:

                correction = (
                    "FP_has_auxiliary_support"
                )

        elif error_type == "false_negative":

            if auxiliary_risk >= 0.40:

                correction = (
                    "FN_candidate_auxiliary_support"
                )

            else:

                correction = (
                    "FN_no_strong_auxiliary_support"
                )

        else:

            correction = "not_applicable"

        # --------------------------------------------------------------
        # Store result
        # --------------------------------------------------------------

        rows.append(
            {
                "index": int(idx),
                "error_type": error_type,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "v2_smishing_probability": probability,
                "message": message,
                "normalized_text": normalized_text,
                "social_score": social_score,
                "social_signals": ",".join(
                    map(str, social_signals)
                ),
                "url_score": url_score,
                "url_signals": ",".join(
                    map(str, url_signals)
                ),
                "obfuscation_detected": obfuscation,
                "auxiliary_risk": auxiliary_risk,
                "correction_analysis": correction,
            }
        )

    result = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Split errors
    # ------------------------------------------------------------------

    fp = result[
        result["error_type"] == "false_positive"
    ]

    fn = result[
        result["error_type"] == "false_negative"
    ]

    # ------------------------------------------------------------------
    # False-positive analysis
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FALSE POSITIVE AUXILIARY ANALYSIS")
    print("=" * 80)

    if len(fp) == 0:

        print("No false positives.")

    else:

        for _, row in fp.iterrows():

            print(
                f"\n[{row['index']}]"
            )

            print(
                f"Message          : {row['message']}"
            )

            print(
                f"Text probability : "
                f"{row['v2_smishing_probability']:.6f}"
            )

            print(
                f"Social score     : "
                f"{row['social_score']:.4f}"
            )

            print(
                f"URL score        : "
                f"{row['url_score']:.4f}"
            )

            print(
                f"Obfuscation      : "
                f"{row['obfuscation_detected']}"
            )

            print(
                f"Auxiliary risk   : "
                f"{row['auxiliary_risk']:.4f}"
            )

            print(
                f"Social signals   : "
                f"{row['social_signals'] or 'none'}"
            )

            print(
                f"URL signals      : "
                f"{row['url_signals'] or 'none'}"
            )

            print(
                f"Analysis         : "
                f"{row['correction_analysis']}"
            )

    # ------------------------------------------------------------------
    # False-negative analysis
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FALSE NEGATIVE AUXILIARY ANALYSIS")
    print("=" * 80)

    if len(fn) == 0:

        print("No false negatives.")

    else:

        for _, row in fn.iterrows():

            print(
                f"\n[{row['index']}]"
            )

            print(
                f"Message          : {row['message']}"
            )

            print(
                f"Text probability : "
                f"{row['v2_smishing_probability']:.6f}"
            )

            print(
                f"Social score     : "
                f"{row['social_score']:.4f}"
            )

            print(
                f"URL score        : "
                f"{row['url_score']:.4f}"
            )

            print(
                f"Obfuscation      : "
                f"{row['obfuscation_detected']}"
            )

            print(
                f"Auxiliary risk   : "
                f"{row['auxiliary_risk']:.4f}"
            )

            print(
                f"Social signals   : "
                f"{row['social_signals'] or 'none'}"
            )

            print(
                f"URL signals      : "
                f"{row['url_signals'] or 'none'}"
            )

            print(
                f"Analysis         : "
                f"{row['correction_analysis']}"
            )

    # ------------------------------------------------------------------
    # Correction potential summary
    # ------------------------------------------------------------------

    fp_low_aux = (
        int((fp["auxiliary_risk"] < 0.20).sum())
        if len(fp)
        else 0
    )

    fn_aux_support = (
        int((fn["auxiliary_risk"] >= 0.40).sum())
        if len(fn)
        else 0
    )

    print("\n" + "=" * 80)
    print("CORRECTION POTENTIAL")
    print("=" * 80)

    print(
        f"FPs with low auxiliary risk : "
        f"{fp_low_aux} / {len(fp)}"
    )

    print(
        f"FNs with auxiliary support  : "
        f"{fn_aux_support} / {len(fn)}"
    )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 80)
    print("SAVED")
    print("=" * 80)

    print(OUTPUT_FILE)

    print("=" * 80)


if __name__ == "__main__":
    main()