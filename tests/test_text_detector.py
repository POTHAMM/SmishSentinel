import os
from pathlib import Path

import pytest

MODEL_ID = os.getenv("SMISHSENTINEL_MODEL_ID", "").strip()
MODEL_PATH = Path(
    os.getenv(
        "SMISHSENTINEL_MODEL_PATH",
        str(Path(__file__).resolve().parents[1] / "models" / "final_roberta_v2"),
    )
).expanduser()
MODEL_AVAILABLE = bool(MODEL_ID) or (MODEL_PATH / "config.json").is_file()

pytestmark = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="Configure a local or hosted SmishSentinel model to run model-integration tests.",
)

pytest.importorskip("transformers")

from app.detectors.text_detector import analyze_text


def test_text_detector_returns_valid_result():
    result = analyze_text(
        "Your bank account has been locked. "
        "Verify immediately."
    )

    assert "smishing_score" in result
    assert "legitimate_score" in result
    assert "predicted_label" in result
    assert "confidence" in result

    assert 0.0 <= result["smishing_score"] <= 1.0
    assert 0.0 <= result["legitimate_score"] <= 1.0
    assert 0.0 <= result["confidence"] <= 1.0


def test_empty_message():
    result = analyze_text("")

    assert result["predicted_label"] == "legitimate"
    assert result["smishing_score"] == 0.0
    assert result["legitimate_score"] == 1.0