from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.preprocessing.normalizer import normalize_message
from app.detectors.social_engineering import analyze_social_engineering
from app.detectors.url_detector import analyze_urls


CHALLENGE_FILE = (
    ROOT / "datasets/processed/targeted_challenge_set_v1.csv"
)

PREDICTION_FILE = (
    ROOT / "results/metrics/roberta_v2_targeted_challenge_predictions.csv"
)

OUTPUT_FILE = (
    ROOT / "results/metrics/v2_full_pipeline_targeted_analysis.csv"
)


def main():

    print("=" * 80)
    print("SmishSentinel - V2 Full Pipeline Error Analysis")
    print("=" * 80)

    challenge = pd.read_csv(CHALLENGE_FILE)
    predictions = pd.read_csv(PREDICTION_FILE)

    print(f"\nChallenge samples : {len(challenge)}")
    print(f"Prediction samples: {len(predictions)}")

    if len(challenge) != len(predictions):
        raise ValueError(
            "Challenge and prediction files have different row counts."
        )

    rows = []

    for index, row in challenge.iterrows():

        message = str(row["message"])
        actual = int(row["label"])

        prediction_row = predictions.iloc[index]

        text_prediction = int(
            prediction_row["predicted_label"]
        )

        text_probability = float(
            prediction_row["smishing_probability"]
        )

        # -----------------------------------------------------------
        # Preprocessing
        # -----------------------------------------------------------

        preprocessing = normalize_message(message)

        normalized_text = preprocessing["normalized_text"]

        # -----------------------------------------------------------
        # Social engineering
        # -----------------------------------------------------------

        social = analyze_social_engineering(
            normalized_text
        )

        social_score = float(
            social.get("risk_score", 0.0)
        )

        social_level = social.get(
            "risk_level",
            "unknown"
        )

        # -----------------------------------------------------------
        # URL analysis
        # -----------------------------------------------------------

        detected_urls = list(
            preprocessing.get("urls", [])
        )

        reconstructed_urls = list(
            preprocessing.get(
                "reconstructed_urls",
                []
            )
        )

        all_urls = list(
            dict.fromkeys(
                detected_urls +
                reconstructed_urls
            )
        )

        url_result = analyze_urls(all_urls)

        url_score = float(
            url_result.get("risk_score", 0.0)
        )

        url_level = url_result.get(
            "risk_level",
            "unknown"
        )

        # -----------------------------------------------------------
        # Obfuscation
        # -----------------------------------------------------------

        obfuscation = bool(
            preprocessing.get(
                "obfuscation_detected",
                False
            )
        )

        # -----------------------------------------------------------
        # Evidence
        # -----------------------------------------------------------

        social_signals = social.get(
            "signals",
            []
        )

        url_signals = url_result.get(
            "signals",
            []
        )

        # -----------------------------------------------------------
        # Text error
        # -----------------------------------------------------------

        text_correct = (
            text_prediction == actual
        )

        # -----------------------------------------------------------
        # Auxiliary evidence
        # -----------------------------------------------------------

        auxiliary_risk = max(
            social_score,
            url_score,
            1.0 if obfuscation else 0.0,
        )

        auxiliary_supports_smishing = (
            auxiliary_risk >= 0.40
        )

        auxiliary_supports_legitimate = (
            auxiliary_risk < 0.40
        )

        # -----------------------------------------------------------
        # Potential correction analysis
        # -----------------------------------------------------------

        potential_correction = "none"

        if text_prediction == 1 and actual == 0:

            if auxiliary_risk < 0.40:
                potential_correction = (
                    "FP_candidate_auxiliary_legitimate"
                )
            else:
                potential_correction = (
                    "FP_auxiliary_also_risky"
                )

        elif text_prediction == 0 and actual == 1:

            if auxiliary_risk >= 0.40:
                potential_correction = (
                    "FN_candidate_auxiliary_smishing"
                )
            else:
                potential_correction = (
                    "FN_auxiliary_insufficient"
                )

        elif text_prediction == actual:

            if actual == 1 and auxiliary_risk >= 0.40:
                potential_correction = (
                    "correct_supported_by_auxiliary"
                )
            elif actual == 0 and auxiliary_risk < 0.40:
                potential_correction = (
                    "correct_supported_by_auxiliary"
                )

        rows.append(
            {
                "index": index,
                "record_id": row.get(
                    "record_id",
                    f"ROW{index + 1:03d}"
                ),
                "category": row.get(
                    "category",
                    "unknown"
                ),
                "message": message,
                "actual_label": actual,
                "text_prediction": text_prediction,
                "text_smishing_probability": text_probability,
                "text_correct": text_correct,
                "social_score": social_score,
                "social_level": social_level,
                "social_signals": "|".join(
                    map(str, social_signals)
                ),
                "url_score": url_score,
                "url_level": url_level,
                "url_signals": "|".join(
                    map(str, url_signals)
                ),
                "url_count": len(all_urls),
                "obfuscation_detected": obfuscation,
                "auxiliary_risk": auxiliary_risk,
                "potential_correction": potential_correction,
            }
        )

    result = pd.DataFrame(rows)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("TEXT MODEL")
    print("=" * 80)

    errors = result[
        result["actual_label"] !=
        result["text_prediction"]
    ]

    fps = result[
        (result["actual_label"] == 0) &
        (result["text_prediction"] == 1)
    ]

    fns = result[
        (result["actual_label"] == 1) &
        (result["text_prediction"] == 0)
    ]

    print(f"Total errors: {len(errors)}")
    print(f"False positives: {len(fps)}")
    print(f"False negatives: {len(fns)}")

    # ---------------------------------------------------------------
    # FP analysis
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FALSE POSITIVE AUXILIARY ANALYSIS")
    print("=" * 80)

    if len(fps) == 0:
        print("No false positives.")
    else:
        for _, row in fps.iterrows():

            print(
                f"\n[{row['record_id']}] "
                f"{row['category']}"
            )

            print(
                f"Message: {row['message']}"
            )

            print(
                f"Text probability : "
                f"{row['text_smishing_probability']:.6f}"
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
                f"{row['potential_correction']}"
            )

    # ---------------------------------------------------------------
    # FN analysis
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FALSE NEGATIVE AUXILIARY ANALYSIS")
    print("=" * 80)

    if len(fns) == 0:
        print("No false negatives.")
    else:
        for _, row in fns.iterrows():

            print(
                f"\n[{row['record_id']}] "
                f"{row['category']}"
            )

            print(
                f"Message: {row['message']}"
            )

            print(
                f"Text probability : "
                f"{row['text_smishing_probability']:.6f}"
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
                f"{row['potential_correction']}"
            )

    # ---------------------------------------------------------------
    # Correction potential
    # ---------------------------------------------------------------

    fp_candidates = result[
        result["potential_correction"] ==
        "FP_candidate_auxiliary_legitimate"
    ]

    fn_candidates = result[
        result["potential_correction"] ==
        "FN_candidate_auxiliary_smishing"
    ]

    print("\n" + "=" * 80)
    print("CORRECTION POTENTIAL")
    print("=" * 80)

    print(
        f"FPs with low auxiliary risk : "
        f"{len(fp_candidates)} / {len(fps)}"
    )

    print(
        f"FNs with auxiliary support  : "
        f"{len(fn_candidates)} / {len(fns)}"
    )

    print("\nPotential FP corrections:")

    if len(fp_candidates):
        for _, row in fp_candidates.iterrows():
            print(
                f"  {row['record_id']} "
                f"aux={row['auxiliary_risk']:.3f} "
                f"| {row['message']}"
            )
    else:
        print("  None")

    print("\nPotential FN corrections:")

    if len(fn_candidates):
        for _, row in fn_candidates.iterrows():
            print(
                f"  {row['record_id']} "
                f"aux={row['auxiliary_risk']:.3f} "
                f"| {row['message']}"
            )
    else:
        print("  None")

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print(f"Saved: {OUTPUT_FILE}")
    print("=" * 80)


if __name__ == "__main__":
    main()