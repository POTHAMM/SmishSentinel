from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AUGMENTATION = ROOT / "datasets/processed/targeted_counterexamples_v2.csv"

REFERENCE_FILES = {
    "final_train": ROOT / "datasets/processed/final_train.csv",
    "final_train_augmented_v1": ROOT / "datasets/processed/final_train_augmented_v1.csv",
    "final_validation": ROOT / "datasets/processed/final_validation.csv",
    "final_test": ROOT / "datasets/processed/final_test.csv",
    "targeted_challenge_v1": ROOT / "datasets/processed/targeted_challenge_set_v1.csv",
    "contrastive_challenge_v1": ROOT / "datasets/processed/contrastive_intent_challenge_v1.csv",
}


def normalize_template(text: str) -> str:
    text = str(text).lower()

    text = re.sub(r"https?://\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "<EMAIL>", text)
    text = re.sub(r"\b\d{4,}\b", "<NUMBER>", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


def load_messages(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "message" not in df.columns:
        raise ValueError(f"'message' column missing from {path}")

    return df


def main():
    print("=" * 80)
    print("SmishSentinel - V3 Augmentation Leakage Audit")
    print("=" * 80)

    aug = load_messages(AUGMENTATION)

    print(f"\nAugmentation samples: {len(aug)}")

    # ------------------------------------------------------------------
    # 1. Basic checks
    # ------------------------------------------------------------------

    print("\n" + "-" * 80)
    print("BASIC CHECKS")
    print("-" * 80)

    exact_dupes = int(aug["message"].duplicated().sum())

    aug_templates = aug["message"].map(normalize_template)
    template_dupes = int(aug_templates.duplicated().sum())

    empty_messages = int(
        aug["message"].isna().sum()
        + (aug["message"].astype(str).str.strip() == "").sum()
    )

    print(f"Exact duplicate messages      : {exact_dupes}")
    print(f"Duplicate normalized templates: {template_dupes}")
    print(f"Empty messages                : {empty_messages}")

    if exact_dupes:
        raise ValueError("FAIL: exact duplicate messages found.")

    if template_dupes:
        raise ValueError("FAIL: normalized template duplicates found.")

    if empty_messages:
        raise ValueError("FAIL: empty messages found.")

    # ------------------------------------------------------------------
    # 2. Exact + normalized overlap
    # ------------------------------------------------------------------

    print("\n" + "-" * 80)
    print("DATASET OVERLAP")
    print("-" * 80)

    augmentation_messages = set(aug["message"].astype(str))
    augmentation_templates = set(aug_templates)

    overlap_summary = []

    for name, path in REFERENCE_FILES.items():

        ref = load_messages(path)

        ref_messages = set(ref["message"].astype(str))
        ref_templates = set(
            ref["message"].astype(str).map(normalize_template)
        )

        exact_overlap = augmentation_messages & ref_messages
        template_overlap = augmentation_templates & ref_templates

        print(
            f"{name:28s} "
            f"exact={len(exact_overlap):3d} "
            f"template={len(template_overlap):3d}"
        )

        overlap_summary.append(
            {
                "dataset": name,
                "exact_overlap": len(exact_overlap),
                "template_overlap": len(template_overlap),
            }
        )

        if exact_overlap:
            print("\nExact overlapping messages:")
            for message in sorted(exact_overlap):
                print("  -", message)

        if template_overlap:
            print("\nNormalized template overlaps:")
            for template in sorted(template_overlap):
                print("  -", template)

    # ------------------------------------------------------------------
    # 3. TF-IDF similarity against all reference datasets
    # ------------------------------------------------------------------

    print("\n" + "-" * 80)
    print("TF-IDF SIMILARITY AUDIT")
    print("-" * 80)

    # Combine all reference messages while preserving dataset names.
    reference_rows = []

    for name, path in REFERENCE_FILES.items():
        ref = load_messages(path)

        for idx, message in enumerate(ref["message"].astype(str)):
            reference_rows.append(
                {
                    "dataset": name,
                    "row": idx,
                    "message": message,
                }
            )

    reference_df = pd.DataFrame(reference_rows)

    corpus = pd.concat(
        [
            aug["message"].astype(str).rename("message"),
            reference_df["message"].astype(str),
        ],
        ignore_index=True,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=100000,
    )

    matrix = vectorizer.fit_transform(corpus)

    aug_matrix = matrix[: len(aug)]
    ref_matrix = matrix[len(aug):]

    similarity = cosine_similarity(
        aug_matrix,
        ref_matrix,
        dense_output=True,
    )

    max_indices = similarity.argmax(axis=1)
    max_scores = similarity.max(axis=1)

    results = []

    for i in range(len(aug)):
        j = int(max_indices[i])
        score = float(max_scores[i])

        results.append(
            {
                "record_id": aug.iloc[i]["record_id"],
                "category": aug.iloc[i]["category"],
                "label": aug.iloc[i]["label"],
                "augmentation_message": aug.iloc[i]["message"],
                "max_similarity": score,
                "nearest_dataset": reference_df.iloc[j]["dataset"],
                "nearest_row": int(reference_df.iloc[j]["row"]),
                "nearest_message": reference_df.iloc[j]["message"],
            }
        )

    similarity_df = pd.DataFrame(results)

    thresholds = [0.70, 0.80, 0.90, 0.95]

    for threshold in thresholds:
        count = int(
            (similarity_df["max_similarity"] >= threshold).sum()
        )
        print(f"Similarity >= {threshold:.2f}: {count}")

    print(
        f"\nHighest TF-IDF similarity: "
        f"{similarity_df['max_similarity'].max():.4f}"
    )

    # Show top 10 closest examples.
    print("\nTop 10 nearest examples:")

    top10 = similarity_df.sort_values(
        "max_similarity",
        ascending=False,
    ).head(10)

    for _, row in top10.iterrows():
        print(
            f"\n[{row['max_similarity']:.4f}] "
            f"{row['record_id']} "
            f"({row['category']})"
        )
        print("NEW :", row["augmentation_message"])
        print("NEAR:", row["nearest_message"])
        print("FROM:", row["nearest_dataset"])

    # ------------------------------------------------------------------
    # 4. Category and label summary
    # ------------------------------------------------------------------

    print("\n" + "-" * 80)
    print("AUGMENTATION DISTRIBUTION")
    print("-" * 80)

    print(
        aug.groupby(["category", "label"])
        .size()
        .to_string()
    )

    # ------------------------------------------------------------------
    # 5. Save audit
    # ------------------------------------------------------------------

    output_dir = ROOT / "results/metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    similarity_path = (
        output_dir / "v3_augmentation_similarity_audit.csv"
    )

    overlap_path = (
        output_dir / "v3_augmentation_overlap_audit.csv"
    )

    similarity_df.to_csv(similarity_path, index=False)
    pd.DataFrame(overlap_summary).to_csv(
        overlap_path,
        index=False,
    )

    # ------------------------------------------------------------------
    # 6. Final verdict
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("FINAL AUDIT")
    print("=" * 80)

    total_exact = sum(
        item["exact_overlap"]
        for item in overlap_summary
    )

    total_template = sum(
        item["template_overlap"]
        for item in overlap_summary
    )

    high_similarity = int(
        (similarity_df["max_similarity"] >= 0.90).sum()
    )

    print(f"Total exact overlaps       : {total_exact}")
    print(f"Total template overlaps    : {total_template}")
    print(f"TF-IDF similarity >= 0.90  : {high_similarity}")
    print(
        f"Highest similarity         : "
        f"{similarity_df['max_similarity'].max():.4f}"
    )

    if (
        total_exact == 0
        and total_template == 0
        and high_similarity == 0
    ):
        print("\nPASS: V3 augmentation is leakage-clean.")
    else:
        print(
            "\nWARNING: Potential leakage detected. "
            "Review the audit before training."
        )

    print(f"\nSaved: {similarity_path}")
    print(f"Saved: {overlap_path}")

    print("=" * 80)


if __name__ == "__main__":
    main()