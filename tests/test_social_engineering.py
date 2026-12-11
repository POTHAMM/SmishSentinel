from app.detectors.social_engineering import (
    analyze_social_engineering,
)


def test_family_new_number():

    message = (
        "Hi Dad I have damaged my phone "
        "so this is my new number"
    )

    result = analyze_social_engineering(
        message
    )

    assert (
        "relationship_reference"
        in result["signals"]
    )

    assert (
        "device_change_context"
        in result["signals"]
    )

    assert result["risk_score"] > 0.0


def test_whatsapp_urgency():

    message = (
        "Hey mum whatsapp me asap on tis number x"
    )

    result = analyze_social_engineering(
        message
    )

    assert (
        "relationship_reference"
        in result["signals"]
    )

    assert (
        "messaging_platform_reference"
        in result["signals"]
    )

    assert (
        "urgency_or_pressure"
        in result["signals"]
    )


def test_delivery_social_engineering():

    message = (
        "I'm trying to deliver your parcel. "
        "Please send me your delivery details asap"
    )

    result = analyze_social_engineering(
        message
    )

    assert (
        "delivery_context"
        in result["signals"]
    )

    assert (
        "help_or_action_request"
        in result["signals"]
    )

    assert (
        "urgency_or_pressure"
        in result["signals"]
    )


def test_normal_conversation():

    message = (
        "Hey, how are you doing today?"
    )

    result = analyze_social_engineering(
        message
    )

    assert result["risk_score"] < 0.40


def test_legitimate_account_question():

    message = (
        "what is your account number?"
    )

    result = analyze_social_engineering(
        message
    )

    # Account language alone must NOT automatically
    # produce high social-engineering risk.
    assert result["risk_score"] < 0.70


def test_empty_message():

    result = analyze_social_engineering("")

    assert result["risk_score"] == 0.0
    assert result["signals"] == []