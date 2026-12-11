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

from app.analyzer import analyze_message


def test_analyzer_returns_complete_result():

    message = (
        "URGENT! Your bank account is locked. "
        "Verify immediately."
    )

    result = analyze_message(message)

    assert result["message"] == message

    assert "preprocessing" in result
    assert "text_analysis" in result
    assert "social_engineering_analysis" in result
    assert "risk_assessment" in result

    risk = result["risk_assessment"]

    assert 0.0 <= risk["risk_score"] <= 1.0

    assert risk["risk_level"] in {
        "safe",
        "suspicious",
        "smishing",
    }


def test_analyzer_handles_normal_message():

    message = (
        "Hey, are you free for dinner tonight?"
    )

    result = analyze_message(message)

    assert "risk_assessment" in result

    assert 0.0 <= result[
        "risk_assessment"
    ]["risk_score"] <= 1.0