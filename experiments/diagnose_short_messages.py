import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analyzer import analyze_message


messages = [
    "Hello.",
    "Thanks.",
    "Good morning.",
    "See you tomorrow.",
    "Call me.",
    "Call me when you can.",
    "Meeting link.",
    "Read this article.",
    "Here is the documentation.",
    "Check this website.",
    "Here is the university website.",
    "Please visit our company website.",
    "Here is the form.",
    "Please see the attached document.",
    "Your request was completed.",
    "Your payment was received.",
    "Your package was delivered.",
    "Your password was changed.",
    "Your account is active.",
    "Thank you for your payment.",
]


print("=" * 80)
print("SmishSentinel - Short Message Diagnostic")
print("=" * 80)

for i, message in enumerate(messages, 1):
    result = analyze_message(message)

    report = result["threat_report"]
    text = result["text_analysis"]
    social = result["social_engineering_analysis"]

    print(f"\n[{i:02d}] {message}")
    print(f"     Verdict : {report['verdict']}")
    print(f"     Risk    : {report['risk_score']:.3f}")
    print(f"     Text    : {text['smishing_score']:.3f}")
    print(f"     Social  : {social['risk_score']:.3f}")


print("\n" + "=" * 80)
print("Diagnostic completed.")
print("=" * 80)