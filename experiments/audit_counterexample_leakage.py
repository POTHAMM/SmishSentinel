from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).resolve().parents[1]

AUGMENTATION = BASE / "datasets" / "processed" / "targeted_counterexamples_v1.csv"

SPLITS = {
    "train": BASE / "datasets" / "processed" / "final_train.csv",
    "validation": BASE / "datasets" / "processed" / "final_validation.csv",
    "test": BASE / "datasets" / "processed" / "final_test.csv",
}


def normalize_template(text: str) -> str:
    """Conservative normalization used for template-overlap checking."""
    text = str(text).lower().strip()

    text = re.sub(r"https?://\S+|www\.\S+", "<URL>", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", "<EMAIL>", text)
    text = re.sub(r"\b\d{4,}\b", "<NUMBER>", text)
    text = re.sub(r"\s+", " ", text)

    return text


def load_messages(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "message" not in df.columns:
        raise ValueError(f"{path.name} does not contain a 'message' column.")

    return df


def main():
    print("=" * 70)
    print("SMISHSENTINEL COUNTEREXAMPLE LEAKAGE AUDIT")
    print("=" * 70)

    aug = load_messages(AUGMENTATION)

    print(f"\nAugmentation samples: {len(aug)}")

    # ---------------------------------------------------------
    # 1. Internal duplicates
    # ---------------------------------------------------------
    exact_duplicates = aug["message"].duplicated().sum()
    template_duplicates = aug["message"].map(normalize_template).duplicated().sum()

    print("\n[1] INTERNAL AUGMENTATION CHECK")
    print(f"Exact duplicate messages: {exact_duplicates}")
    print(f"Duplicate normalized templates: {template_duplicates}")

    # ---------------------------------------------------------
    # 2. Exact / normalized overlap with each split
    # ---------------------------------------------------------
    aug_exact = set(aug["message"].astype(str).str.strip())
    aug_templates = set(aug["message"].map(normalize_template))

    print("\n[2] CROSS-SPLIT EXACT / TEMPLATE OVERLAP")

    for split_name, split_path in SPLITS.items():
        df = load_messages(split_path)

        split_exact = set(df["message"].astype(str).str.strip())
        split_templates = set(df["message"].map(normalize_template))

        exact_overlap = aug_exact & split_exact
        template_overlap = aug_templates & split_templates

        print(f"\n{split_name.upper()}")
        print(f"Samples: {len(df)}")
        print(f"Exact overlaps: {len(exact_overlap)}")
        print(f"Template overlaps: {len(template_overlap)}")

        if exact_overlap:
            print("Exact overlapping messages:")
            for msg in sorted(exact_overlap):
                print(f"  - {msg}")

        if template_overlap:
            print("Template-overlapping messages:")
            for template in sorted(template_overlap):
                print(f"  - {template}")

    # ---------------------------------------------------------
    # 3. Similarity audit against train
    # ---------------------------------------------------------
    train = load_messages(SPLITS["train"])

    print("\n[3] SEMANTIC SIMILARITY AUDIT AGAINST TRAIN")

    corpus = train["message"].astype(str).tolist()
    augmentation_messages = aug["message"].astype(str).tolist()

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(corpus + augmentation_messages)

    train_matrix = matrix[: len(corpus)]
    aug_matrix = matrix[len(corpus):]

    similarities = cosine_similarity(aug_matrix, train_matrix)

    max_similarities = similarities.max(axis=1)
    nearest_indices = similarities.argmax(axis=1)

    threshold = 0.90

    high_similarity_count = int((max_similarities >= threshold).sum())

    print(f"Similarity threshold: {threshold}")
    print(f"Augmentation samples >= threshold: {high_similarity_count}")

    print("\nHighest similarity examples:")

    top_indices = sorted(
        range(len(aug)),
        key=lambda i: max_similarities[i],
        reverse=True,
    )[:10]

    for i in top_indices:
        nearest = corpus[nearest_indices[i]]

        print(f"\n{aug.iloc[i]['record_id']}")
        print(f"Augmentation: {aug.iloc[i]['message']}")
        print(f"Similarity:   {max_similarities[i]:.4f}")
        print(f"Nearest train: {nearest}")

    # ---------------------------------------------------------
    # 4. Final decision
    # ---------------------------------------------------------
    exact_total = 0
    template_total = 0

    for split_path in SPLITS.values():
        df = load_messages(split_path)

        split_exact = set(df["message"].astype(str).str.strip())
        split_templates = set(df["message"].map(normalize_template))

        exact_total += len(aug_exact & split_exact)
        template_total += len(aug_templates & split_templates)

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(f"Internal exact duplicates:       {exact_duplicates}")
    print(f"Internal template duplicates:    {template_duplicates}")
    print(f"Cross-split exact overlaps:      {exact_total}")
    print(f"Cross-split template overlaps:   {template_total}")
    print(f"Train similarities >= {threshold}: {high_similarity_count}")

    if exact_total == 0 and template_total == 0:
        print("\nPASS: No exact or normalized-template leakage detected.")

    else:
        print("\nWARNING: Potential leakage detected.")
        print("Review the overlapping samples before training.")

    print("\nAudit complete.")


if __name__ == "__main__":
    main()