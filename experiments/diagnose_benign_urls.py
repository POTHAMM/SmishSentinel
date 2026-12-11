import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analyzer import analyze_message


messages = [
    "Check out the event details here: https://www.google.com",
    "Here is the university website: https://www.karnavatiuniversity.com",
    "You can find the documentation here: https://docs.python.org",
    "Please visit our company website at https://example.com",
    "Here is the meeting link: https://meet.google.com",
    "Check the weather here: https://www.weather.com",
    "I found this article interesting: https://www.wikipedia.org",
    "You can download the form here: https://example.com/form.pdf",
    "Our class schedule is available at https://example.com/schedule",
    "See you tomorrow! Here is the venue: https://maps.google.com",
]


print("=" * 80)
print("SmishSentinel - Benign URL Diagnostic")
print("=" * 80)


for i, message in enumerate(messages, 1):
    result = analyze_message(message)

    report = result["threat_report"]
    text = result["text_analysis"]
    url = result["url_analysis"]

    print(f"\n[{i:02d}] {message}")
    print(f"     Verdict : {report['verdict']}")
    print(f"     Risk    : {report['risk_score']:.3f}")
    print(f"     Text    : {text['smishing_score']:.3f}")
    print(f"     URL     : {url['risk_score']:.3f}")
    print(f"     Signals : {url.get('signals', [])}")


print("\n" + "=" * 80)
print("Diagnostic completed.")
print("=" * 80)