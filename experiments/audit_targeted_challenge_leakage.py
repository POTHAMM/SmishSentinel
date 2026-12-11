from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).resolve().parents[1]

CHALLENGE_PATH = (
    BASE / "datasets" / "processed" / "targeted_challenge_set_v1.csv"
)

SPLITS = {
    "train": BASE / "datasets" / "processed" / "final_train.csv",
    "augmented_train": (
        BASE / "datasets" / "processed" / "final_train_augmented_v1.csv"
    ),
    "validation": BASE / "datasets" / "processed" / "final_validation.csv",
    "test": BASE / "datasets" / "processed" / "final_test.csv",
}


def normalize_template(text: str) -> str:
    text = str(text).lower().strip()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text,
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        "<EMAIL>",
        text,
    )

    text = re.sub(
        r"\b\d{4,}\b",
        "<NUMBER>",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text


def load_messages(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "message" not in df.columns:
        raise ValueError(
            f"{path.name} does not contain a 'message' column."
        )

    return df


def main():

    print("=" * 70)
    print("SMISHSENTINEL TARGETED CHALLENGE LEAKAGE AUDIT")
    print("=" * 70)

    challenge = load_messages(CHALLENGE_PATH)

    print(f"\nChallenge samples: {len(challenge)}")

    # ---------------------------------------------------------
    # Internal duplicates
    # ---------------------------------------------------------

    exact_duplicates = challenge["message"].duplicated().sum()

    challenge_templates = challenge["message"].map(
        normalize_template
    )

    template_duplicates = challenge_templates.duplicated().sum()

    print("\n[1] INTERNAL CHALLENGE CHECK")
    print(f"Exact duplicate messages: {exact_duplicates}")
    print(f"Duplicate normalized templates: {template_duplicates}")

    # ---------------------------------------------------------
    # Cross-dataset exact/template overlap
    # ---------------------------------------------------------

    challenge_exact = set(
        challenge["message"]
        .astype(str)
        .str.strip()
    )

    challenge_template_set = set(
        challenge_templates
    )

    print("\n[2] CROSS-DATASET EXACT / TEMPLATE OVERLAP")

    total_exact = 0
    total_template = 0

    for name, path in SPLITS.items():

        df = load_messages(path)

        split_exact = set(
            df["message"]
            .astype(str)
            .str.strip()
        )

        split_templates = set(
            df["message"].map(normalize_template)
        )

        exact_overlap = challenge_exact & split_exact
        template_overlap = challenge_template_set & split_templates

        total_exact += len(exact_overlap)
        total_template += len(template_overlap)

        print(f"\n{name.upper()}")
        print(f"Samples: {len(df)}")
        print(f"Exact overlaps: {len(exact_overlap)}")
        print(f"Template overlaps: {len(template_overlap)}")

        if exact_overlap:
            print("Exact overlaps:")
            for msg in sorted(exact_overlap):
                print(f"  - {msg}")

        if template_overlap:
            print("Template overlaps:")
            for template in sorted(template_overlap):
                print(f"  - {template}")

    # ---------------------------------------------------------
    # Semantic similarity against original training set
    # ---------------------------------------------------------

    train = load_messages(SPLITS["train"])

    train_messages = (
        train["message"]
        .astype(str)
        .tolist()
    )

    challenge_messages = (
        challenge["message"]
        .astype(str)
        .tolist()
    )

    print("\n[3] SEMANTIC SIMILARITY AUDIT")
    print("Comparing challenge set against original training data.")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=100000,
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(
        train_messages + challenge_messages
    )

    train_matrix = matrix[:len(train_messages)]
    challenge_matrix = matrix[len(train_messages):]

    similarities = cosine_similarity(
        challenge_matrix,
        train_matrix,
    )

    max_similarity = similarities.max(axis=1)
    nearest_index = similarities.argmax(axis=1)

    thresholds = [0.90, 0.80, 0.70]

    for threshold in thresholds:
        count = int(
            (max_similarity >= threshold).sum()
        )

        print(
            f"Challenge samples >= {threshold:.2f}: {count}"
        )

    print("\nHighest similarity examples:")

    top_indices = sorted(
        range(len(challenge)),
        key=lambda i: max_similarity[i],
        reverse=True,
    )[:10]

    for i in top_indices:

        print(f"\n{challenge.iloc[i]['record_id']}")
        print(
            f"Category:     "
            f"{challenge.iloc[i]['category']}"
        )
        print(
            f"Challenge:    "
            f"{challenge.iloc[i]['message']}"
        )
        print(
            f"Similarity:   "
            f"{max_similarity[i]:.4f}"
        )
        print(
            f"Nearest train:"
            f" {train_messages[nearest_index[i]]}"
        )

    # ---------------------------------------------------------
    # Final summary
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print(
        f"Internal exact duplicates:     "
        f"{exact_duplicates}"
    )

    print(
        f"Internal template duplicates:  "
        f"{template_duplicates}"
    )

    print(
        f"Cross-dataset exact overlaps:  "
        f"{total_exact}"
    )

    print(
        f"Cross-dataset template overlap:"
        f" {total_template}"
    )

    if (
        exact_duplicates == 0
        and template_duplicates == 0
        and total_exact == 0
        and total_template == 0
    ):
        print(
            "\nPASS: No exact or normalized-template "
            "leakage detected."
        )
    else:
        print(
            "\nWARNING: Potential leakage detected."
        )

    print("\nChallenge audit complete.")


if __name__ == "__main__":
    main()