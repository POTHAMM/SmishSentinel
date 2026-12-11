"""
SmishSentinel - Security-Aware SMS Normalizer

This module preprocesses SMS messages while preserving
security-relevant information such as URLs, phone numbers,
punctuation, and suspicious obfuscation.
"""

import re
import unicodedata
from typing import Any


# Standard URL pattern.
URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"]+",
    re.IGNORECASE,
)

# Likely phone-number pattern.
PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)"
)


def normalize_unicode(text: str) -> str:
    """Normalize Unicode characters while preserving readable text."""
    return unicodedata.normalize("NFKC", text)


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def extract_urls(text: str) -> list[str]:
    """Extract standard HTTP/HTTPS/www URLs."""
    return URL_PATTERN.findall(text)


def extract_phone_numbers(text: str) -> list[str]:
    """Extract likely phone numbers."""
    matches = PHONE_PATTERN.findall(text)

    return [
        re.sub(r"\s+", " ", number).strip()
        for number in matches
    ]


def detect_defanged_url(text: str) -> bool:
    """
    Detect common URL defanging techniques.

    Examples:
        hxxp://
        hxxps://
        example[.]com
        example(.)com
    """

    patterns = [
        r"hxxps?://",
        r"\[\.\]",
        r"\(\.\)",
        r"\[\:\]",
        r"\(\:\)",
    ]

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in patterns
    )


def detect_zero_width_characters(text: str) -> bool:
    """
    Detect invisible Unicode characters that can be used
    to evade text-based security filters.
    """

    zero_width_characters = {
        "\u200b",  # Zero Width Space
        "\u200c",  # Zero Width Non-Joiner
        "\u200d",  # Zero Width Joiner
        "\u2060",  # Word Joiner
        "\ufeff",  # Zero Width No-Break Space
    }

    return any(
        character in text
        for character in zero_width_characters
    )


def detect_leetspeak(text: str) -> bool:
    """
    Detect possible character substitutions used to
    evade keyword-based detection.

    Examples:
        acc0unt
        l0gin
        ver1fy
        p4ssword
    """

    substitutions = {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
    }

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text)

    for word in words:

        if not any(
            character in substitutions
            for character in word
        ):
            continue

        translated = "".join(
            substitutions.get(character, character.lower())
            for character in word
        )

        if translated != word.lower():

            if len(word) >= 4 and re.search(
                r"[a-zA-Z]",
                word
            ):
                return True

    return False


def detect_obfuscation(text: str) -> dict[str, bool]:
    """Detect common SMS security-filter evasion techniques."""

    defanged_url = detect_defanged_url(text)

    zero_width = detect_zero_width_characters(text)

    leetspeak = detect_leetspeak(text)

    return {
        "defanged_url": defanged_url,
        "zero_width_characters": zero_width,
        "leetspeak": leetspeak,
        "obfuscation_detected": (
            defanged_url
            or zero_width
            or leetspeak
        ),
    }


def reconstruct_defanged_urls(text: str) -> list[str]:
    """
    Reconstruct common defanged URLs for later analysis.

    The original SMS is never modified.
    """

    reconstructed = text

    reconstructed = re.sub(
        r"hxxps://",
        "https://",
        reconstructed,
        flags=re.IGNORECASE,
    )

    reconstructed = re.sub(
        r"hxxp://",
        "http://",
        reconstructed,
        flags=re.IGNORECASE,
    )

    reconstructed = reconstructed.replace(
        "[.]",
        ".",
    )

    reconstructed = reconstructed.replace(
        "(.)",
        ".",
    )

    reconstructed = reconstructed.replace(
        "[ : ]",
        ":",
    )

    urls = extract_urls(reconstructed)

    return urls


def normalize_message(text: str) -> dict[str, Any]:
    """
    Process an SMS message and return structured
    security-relevant features.

    The original message is preserved because security
    analysis should retain the original evidence.
    """

    if not isinstance(text, str):
        raise TypeError(
            "SMS message must be a string."
        )

    original_text = text

    # 1. Unicode normalization.
    normalized_text = normalize_unicode(text)

    # 2. Whitespace normalization.
    normalized_text = normalize_whitespace(
        normalized_text
    )

    # 3. Extract standard indicators.
    urls = extract_urls(normalized_text)

    phone_numbers = extract_phone_numbers(
        normalized_text
    )

    # 4. Detect obfuscation.
    obfuscation = detect_obfuscation(
        normalized_text
    )

    # 5. Reconstruct defanged URLs for analysis.
    reconstructed_urls = reconstruct_defanged_urls(
        normalized_text
    )

    return {
        "original_text": original_text,
        "normalized_text": normalized_text,
        "urls": urls,
        "reconstructed_urls": reconstructed_urls,
        "phone_numbers": phone_numbers,
        "has_url": bool(urls or reconstructed_urls),
        "has_phone_number": bool(phone_numbers),
        **obfuscation,
    }


if __name__ == "__main__":

    test_messages = [
        (
            "TEST 1 - Defanged URL",
            "URGENT! Verify your account at "
            "hxxps://secure-bank[.]com/login"
        ),
        (
            "TEST 2 - Leetspeak",
            "Your acc0unt is locked. "
            "Ver1fy your l0gin immediately."
        ),
        (
            "TEST 3 - Zero-width character",
            "URGENT! Your account\u200bis locked. "
            "Please verify immediately."
        ),
    ]

    print()
    print("=== SmishSentinel Normalizer Test Suite ===")

    for test_name, message in test_messages:

        print()
        print(f"--- {test_name} ---")

        result = normalize_message(message)

        print(f"Normalized: {result['normalized_text']}")
        print(f"URLs: {result['urls']}")
        print(f"Reconstructed URLs: {result['reconstructed_urls']}")
        print(f"Phone numbers: {result['phone_numbers']}")
        print(f"Defanged URL: {result['defanged_url']}")
        print(
            f"Zero-width characters: "
            f"{result['zero_width_characters']}"
        )
        print(f"Leetspeak: {result['leetspeak']}")
        print(
            f"Obfuscation detected: "
            f"{result['obfuscation_detected']}"
        )