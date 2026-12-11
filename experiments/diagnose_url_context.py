import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analyzer import analyze_message


cases = [
    (
        "BENIGN01",
        "Check this website: https://www.google.com",
    ),
    (
        "BENIGN02",
        "Here is the university website: https://www.karnavatiuniversity.com",
    ),
    (
        "BENIGN03",
        "Read this article: https://www.wikipedia.org",
    ),
    (
        "BENIGN04",
        "Here is the documentation: https://docs.python.org",
    ),
    (
        "BENIGN05",
        "Meeting link: https://meet.google.com",
    ),
    (
        "MALICIOUS01",
        "URGENT! Your bank account is locked. Verify immediately at https://secure-account.xyz/verify",
    ),
    (
        "MALICIOUS02",
        "Your account has been suspended. Confirm your identity now at https://secure-bank.xyz/login",
    ),
    (
        "MALICIOUS03",
        "Your package is on hold. Pay the delivery fee immediately at https://delivery-check.xyz/pay",
    ),
    (
        "MALICIOUS04",
        "You have won a reward! Claim it now at https://reward-claim.xyz/winner",
    ),
    (
        "MALICIOUS05",
        "Security alert! Verify your password immediately: https://account-security.xyz/login",
    ),
]


print("=" * 80)
print("SmishSentinel - URL Context Diagnostic")
print("=" * 80)

for case_id, message in cases:
    result = analyze_message(message)

    report = result["threat_report"]
    text = result["text_analysis"]
    url = result["url_analysis"]

    print(f"\n[{case_id}]")
    print(f"Message : {message}")
    print(f"Verdict : {report['verdict']}")
    print(f"Risk    : {report['risk_score']:.3f}")
    print(f"Text    : {text['smishing_score']:.3f}")
    print(f"URL     : {url['risk_score']:.3f}")
    print(f"Signals : {url.get('signals', [])}")


print("\n" + "=" * 80)
print("Diagnostic completed.")
print("=" * 80)