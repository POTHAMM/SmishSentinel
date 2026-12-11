from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


BASE = Path(__file__).resolve().parents[1]

CHALLENGE_PATH = (
    BASE / "datasets" / "processed"
    / "contrastive_intent_challenge_v1.csv"
)

CHECK_FILES = {
    "train": BASE / "datasets" / "processed" / "final_train.csv",
    "augmented_train": (
        BASE / "datasets" / "processed"
        / "final_train_augmented_v1.csv"
    ),
    "validation": (
        BASE / "datasets" / "processed"
        / "final_validation.csv"
    ),
    "test": (
        BASE / "datasets" / "processed"
        / "final_test.csv"
    ),
    "targeted_challenge": (
        BASE / "datasets" / "processed"
        / "targeted_challenge_set_v1.csv"
    ),
}


def normalize_template(text):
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

    text = re.sub(r"\s+", " ", text)

    return text


def main():

    print("=" * 70)
    print("CONTRASTIVE CHALLENGE LEAKAGE AUDIT")
    print("=" * 70)

    challenge = pd.read_csv(CHALLENGE_PATH)

    print(f"\nChallenge samples: {len(challenge)}")
    print(f"Challenge pairs:   {challenge['pair_id'].nunique()}")

    # ---------------------------------------------------------
    # Internal duplicates
    # ---------------------------------------------------------

    exact_duplicates = challenge["message"].duplicated().sum()

    templates = challenge["message"].map(
        normalize_template
    )

    template_duplicates = templates.duplicated().sum()

    print("\n[1] INTERNAL CHECK")
    print(f"Exact duplicates:       {exact_duplicates}")
    print(f"Template duplicates:    {template_duplicates}")

    # ---------------------------------------------------------
    # Cross-set exact/template overlap
    # ---------------------------------------------------------

    challenge_exact = set(
        challenge["message"]
        .astype(str)
        .str.strip()
    )

    challenge_templates = set(templates)

    total_exact = 0
    total_template = 0

    print("\n[2] CROSS-DATASET OVERLAP")

    for name, path in CHECK_FILES.items():

        df = pd.read_csv(path)

        exact_set = set(
            df["message"]
            .astype(str)
            .str.strip()
        )

        template_set = set(
            df["message"].map(normalize_template)
        )

        exact_overlap = challenge_exact & exact_set
        template_overlap = (
            challenge_templates & template_set
        )

        total_exact += len(exact_overlap)
        total_template += len(template_overlap)

        print(f"\n{name.upper()}")
        print(f"Exact overlaps:    {len(exact_overlap)}")
        print(f"Template overlaps: {len(template_overlap)}")

    # ---------------------------------------------------------
    # Similarity against original training
    # ---------------------------------------------------------

    train = pd.read_csv(
        CHECK_FILES["train"]
    )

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

    print("\n[3] TF-IDF SIMILARITY")
    print("Comparing against original training set.")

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

    for threshold in [0.90, 0.80, 0.70]:

        count = int(
            (max_similarity >= threshold).sum()
        )

        print(
            f"Samples >= {threshold:.2f}: {count}"
        )

    print("\nTop 5 nearest training examples:")

    top_indices = sorted(
        range(len(challenge)),
        key=lambda i: max_similarity[i],
        reverse=True,
    )[:5]

    for i in top_indices:

        print("\n" + "-" * 60)

        print(
            f"Challenge: "
            f"{challenge.iloc[i]['record_id']}"
        )

        print(
            f"Message: "
            f"{challenge.iloc[i]['message']}"
        )

        print(
            f"Similarity: "
            f"{max_similarity[i]:.4f}"
        )

        print(
            f"Nearest training message: "
            f"{train_messages[nearest_index[i]]}"
        )

    # ---------------------------------------------------------
    # Summary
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
        f"Cross-set exact overlaps:      "
        f"{total_exact}"
    )

    print(
        f"Cross-set template overlaps:   "
        f"{total_template}"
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


if __name__ == "__main__":
    main()