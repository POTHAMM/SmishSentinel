"""
SmishSentinel - RoBERTa Text Detector

Loads the trained SmishSentinel RoBERTa model and
produces a probability score for the smishing class.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "final_roberta_v2"
)

# Set SMISHSENTINEL_MODEL_ID to a Hugging Face model repository ID, or
# SMISHSENTINEL_MODEL_PATH to a local model directory. The hosted ID takes
# precedence when both are supplied.
MODEL_ID = os.getenv("SMISHSENTINEL_MODEL_ID", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None
MODEL_PATH = Path(
    os.getenv("SMISHSENTINEL_MODEL_PATH", str(DEFAULT_MODEL_PATH))
).expanduser()

MAX_LENGTH = 128


# ============================================================
# Device
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Model loading
# ============================================================

_tokenizer = None
_model = None


def _load_model() -> tuple[Any, Any]:
    """
    Load the trained RoBERTa model and tokenizer.

    Models are loaded lazily so importing this module
    does not immediately consume GPU memory.
    """

    global _tokenizer
    global _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    if MODEL_ID:
        model_source = MODEL_ID
    else:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained SmishSentinel RoBERTa model was not found.\n"
                f"Checked local path: {MODEL_PATH}\n\n"
                "Set SMISHSENTINEL_MODEL_ID to a hosted Hugging Face "
                "model repository ID, or set SMISHSENTINEL_MODEL_PATH "
                "to a local model directory."
            )
        model_source = str(MODEL_PATH)

    print(
        "Loading SmishSentinel RoBERTa model from:\n"
        f"{model_source}"
    )

    _tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        token=HF_TOKEN,
    )

    _model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        token=HF_TOKEN,
    )

    _model.to(DEVICE)
    _model.eval()

    print(
        f"RoBERTa device: {DEVICE}"
    )

    return _tokenizer, _model


# ============================================================
# Text analysis
# ============================================================

def analyze_text(
    message: str,
) -> dict[str, Any]:
    """
    Analyze a single SMS message using the trained RoBERTa model.

    Parameters
    ----------
    message:
        SMS/message text to classify.

    Returns
    -------
    dict
        Structured prediction containing:

        - smishing_score
        - legitimate_score
        - predicted_label
        - confidence
        - model
    """

    if not isinstance(message, str):
        raise TypeError(
            "message must be a string."
        )

    message = message.strip()

    if not message:
        return {
            "smishing_score": 0.0,
            "legitimate_score": 1.0,
            "predicted_label": "legitimate",
            "confidence": 0.0,
            "model": "roberta-base-v2",
        }

    tokenizer, model = _load_model()

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

    encoded = tokenizer(
        message,
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    encoded = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(
            **encoded
        )

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1,
        )[0]

    # Label 0 = legitimate
    # Label 1 = smishing

    legitimate_score = float(
        probabilities[0].item()
    )

    smishing_score = float(
        probabilities[1].item()
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    if smishing_score >= legitimate_score:
        predicted_label = "smishing"
        confidence = smishing_score
    else:
        predicted_label = "legitimate"
        confidence = legitimate_score

    # --------------------------------------------------------
    # Result
    # --------------------------------------------------------

    return {
        "smishing_score": round(
            smishing_score,
            4,
        ),
        "legitimate_score": round(
            legitimate_score,
            4,
        ),
        "predicted_label": predicted_label,
        "confidence": round(
            confidence,
            4,
        ),
        "model": "roberta-base-v2",
    }
