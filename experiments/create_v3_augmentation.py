import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd


OUTPUT = Path("datasets/processed/targeted_counterexamples_v2.csv")


examples = [

    # ============================================================
    # LEGITIMATE - URL / RESOURCE SHARING (35)
    # ============================================================

    (1, "legitimate_url_resource", "Here is the campus portal: https://campus.example.edu", 0),
    (2, "legitimate_url_resource", "You can check the timetable here: https://example.edu/timetable", 0),
    (3, "legitimate_url_resource", "The event information is available at https://events.example.org", 0),
    (4, "legitimate_url_resource", "Here is the map for tomorrow's meeting: https://maps.example.com/location", 0),
    (5, "legitimate_url_resource", "You can read the article here: https://news.example.org/article", 0),
    (6, "legitimate_url_resource", "The course material is available here: https://learn.example.edu/course", 0),
    (7, "legitimate_url_resource", "Please use this link to join the online class: https://meet.example.edu/class", 0),
    (8, "legitimate_url_resource", "Here is the registration form: https://forms.example.org/register", 0),
    (9, "legitimate_url_resource", "Our project documentation is here: https://docs.example.org/project", 0),
    (10, "legitimate_url_resource", "You can find the meeting notes here: https://drive.example.org/notes", 0),
    (11, "legitimate_url_resource", "Here is the restaurant menu for tonight: https://menu.example.com", 0),
    (12, "legitimate_url_resource", "The conference schedule is posted here: https://conference.example.org/schedule", 0),
    (13, "legitimate_url_resource", "You can view the university notice here: https://example.edu/notice", 0),
    (14, "legitimate_url_resource", "Here is the PDF for today's assignment: https://files.example.edu/assignment.pdf", 0),
    (15, "legitimate_url_resource", "The library catalogue is available at https://library.example.edu", 0),
    (16, "legitimate_url_resource", "Here is the bus route information: https://transport.example.org/routes", 0),
    (17, "legitimate_url_resource", "The club meeting details are here: https://clubs.example.edu/details", 0),
    (18, "legitimate_url_resource", "You can see the photos from the event here: https://photos.example.com/event", 0),
    (19, "legitimate_url_resource", "Here is the shared document for our group: https://docs.example.com/team", 0),
    (20, "legitimate_url_resource", "The exam timetable has been published here: https://example.edu/exams", 0),
    (21, "legitimate_url_resource", "You can find the workshop agenda here: https://workshop.example.org/agenda", 0),
    (22, "legitimate_url_resource", "Here is the weather forecast for the trip: https://weather.example.org", 0),
    (23, "legitimate_url_resource", "The restaurant reservation details are here: https://booking.example.com/details", 0),
    (24, "legitimate_url_resource", "Please see the project repository here: https://git.example.org/project", 0),
    (25, "legitimate_url_resource", "Here is the presentation from yesterday: https://files.example.org/presentation", 0),
    (26, "legitimate_url_resource", "The student handbook can be found here: https://example.edu/handbook", 0),
    (27, "legitimate_url_resource", "Here is the venue information for the event: https://events.example.com/venue", 0),
    (28, "legitimate_url_resource", "You can check the public holiday calendar here: https://calendar.example.org", 0),
    (29, "legitimate_url_resource", "Here is the survey for our class project: https://survey.example.edu", 0),
    (30, "legitimate_url_resource", "The instructions for the competition are here: https://competition.example.org/rules", 0),
    (31, "legitimate_url_resource", "You can download the meeting agenda from https://files.example.com/agenda", 0),
    (32, "legitimate_url_resource", "Here is the official club page: https://club.example.edu", 0),
    (33, "legitimate_url_resource", "The travel itinerary is available here: https://travel.example.org/itinerary", 0),
    (34, "legitimate_url_resource", "You can view the lecture recording here: https://media.example.edu/lecture", 0),
    (35, "legitimate_url_resource", "Here is the information page we discussed: https://info.example.org/page", 0),

    # ============================================================
    # LEGITIMATE - SECURITY (20)
    # ============================================================

    (36, "legitimate_security", "Your security settings were updated successfully. No further action is required.", 0),
    (37, "legitimate_security", "Your password change was completed successfully.", 0),
    (38, "legitimate_security", "Your recent login was successful.", 0),
    (39, "legitimate_security", "Your account security review has been completed.", 0),
    (40, "legitimate_security", "Your two-factor authentication settings were updated.", 0),
    (41, "legitimate_security", "Your security preferences have been saved.", 0),
    (42, "legitimate_security", "Your account is currently active and secure.", 0),
    (43, "legitimate_security", "The requested security update has been completed.", 0),
    (44, "legitimate_security", "Your login notification settings were changed successfully.", 0),
    (45, "legitimate_security", "Your device security check has been completed.", 0),
    (46, "legitimate_security", "Your account recovery settings were updated.", 0),
    (47, "legitimate_security", "Your security verification has been completed.", 0),
    (48, "legitimate_security", "Your account protection settings are now active.", 0),
    (49, "legitimate_security", "The security review for your account is complete.", 0),
    (50, "legitimate_security", "Your authentication settings were successfully updated.", 0),
    (51, "legitimate_security", "Your recent sign-in was recorded successfully.", 0),
    (52, "legitimate_security", "Your account preferences have been saved securely.", 0),
    (53, "legitimate_security", "The requested password update has been completed.", 0),
    (54, "legitimate_security", "Your security notification preferences are now active.", 0),
    (55, "legitimate_security", "Your account access settings were updated successfully.", 0),

    # ============================================================
    # LEGITIMATE - FINANCIAL (20)
    # ============================================================

    (56, "legitimate_financial", "Your payment was received successfully.", 0),
    (57, "legitimate_financial", "Your bank transfer has been completed.", 0),
    (58, "legitimate_financial", "Your refund has been processed.", 0),
    (59, "legitimate_financial", "Your invoice has been paid.", 0),
    (60, "legitimate_financial", "Your transaction was completed successfully.", 0),
    (61, "legitimate_financial", "The payment has been credited to your account.", 0),
    (62, "legitimate_financial", "Your transfer was received by the recipient.", 0),
    (63, "legitimate_financial", "The requested refund is now complete.", 0),
    (64, "legitimate_financial", "Your payment receipt is now available.", 0),
    (65, "legitimate_financial", "The monthly bill has been paid successfully.", 0),
    (66, "legitimate_financial", "Your card payment was completed.", 0),
    (67, "legitimate_financial", "The transaction has been recorded successfully.", 0),
    (68, "legitimate_financial", "Your account statement is now available.", 0),
    (69, "legitimate_financial", "Your scheduled payment was processed.", 0),
    (70, "legitimate_financial", "The invoice payment was received.", 0),
    (71, "legitimate_financial", "Your recent purchase payment was completed.", 0),
    (72, "legitimate_financial", "The transfer confirmation has been recorded.", 0),
    (73, "legitimate_financial", "Your payment history has been updated.", 0),
    (74, "legitimate_financial", "Your refund has been credited successfully.", 0),
    (75, "legitimate_financial", "The billing update has been completed.", 0),

    # ============================================================
    # LEGITIMATE - DELIVERY (15)
    # ============================================================

    (76, "legitimate_delivery", "Your package was delivered successfully.", 0),
    (77, "legitimate_delivery", "Your parcel is scheduled to arrive tomorrow.", 0),
    (78, "legitimate_delivery", "Your order has been dispatched.", 0),
    (79, "legitimate_delivery", "Your delivery is scheduled for Friday.", 0),
    (80, "legitimate_delivery", "Your shipment has arrived at the local facility.", 0),
    (81, "legitimate_delivery", "Your order is now on its way.", 0),
    (82, "legitimate_delivery", "The courier delivered your package this afternoon.", 0),
    (83, "legitimate_delivery", "Your parcel has reached the destination city.", 0),
    (84, "legitimate_delivery", "Your delivery has been completed.", 0),
    (85, "legitimate_delivery", "Your order is expected later today.", 0),
    (86, "legitimate_delivery", "The shipment has been dispatched successfully.", 0),
    (87, "legitimate_delivery", "Your package arrived safely.", 0),
    (88, "legitimate_delivery", "The delivery driver has completed the delivery.", 0),
    (89, "legitimate_delivery", "Your order is ready for collection.", 0),
    (90, "legitimate_delivery", "Your parcel is expected this afternoon.", 0),

    # ============================================================
    # LEGITIMATE - REWARD / PROMOTIONAL (10)
    # ============================================================

    (91, "legitimate_reward", "Members receive a discount on selected items this weekend.", 0),
    (92, "legitimate_reward", "Your membership includes a free drink with today's purchase.", 0),
    (93, "legitimate_reward", "The store is offering free delivery on orders today.", 0),
    (94, "legitimate_reward", "Students can receive a discount with a valid ID.", 0),
    (95, "legitimate_reward", "There is a special offer on selected products this week.", 0),
    (96, "legitimate_reward", "You can use your member discount at checkout.", 0),
    (97, "legitimate_reward", "The loyalty programme has added a new member benefit.", 0),
    (98, "legitimate_reward", "Free entry is available for registered students.", 0),
    (99, "legitimate_reward", "Members can enjoy a seasonal promotion in store.", 0),
    (100, "legitimate_reward", "Your loyalty discount is available on your next purchase.", 0),

    # ============================================================
    # MALICIOUS - URL / RESOURCE (15)
    # ============================================================

    (101, "malicious_url_resource", "Your account has been restricted. Restore access immediately at https://account-check.xyz/restore", 1),
    (102, "malicious_url_resource", "Your payment needs verification. Confirm your details at https://secure-payment.xyz/check", 1),
    (103, "malicious_url_resource", "Your parcel is waiting. Pay the outstanding fee at https://parcel-fee.xyz/pay", 1),
    (104, "malicious_url_resource", "Security verification required now: https://account-verify.xyz/login", 1),
    (105, "malicious_url_resource", "Your reward expires today. Claim it at https://reward-center.xyz/claim", 1),
    (106, "malicious_url_resource", "Your bank access has been suspended. Reactivate it at https://bank-access.xyz/reactivate", 1),
    (107, "malicious_url_resource", "Confirm your delivery address immediately: https://delivery-confirm.xyz/address", 1),
    (108, "malicious_url_resource", "Your account requires an urgent security check: https://security-check.xyz/verify", 1),
    (109, "malicious_url_resource", "A refund is waiting for you. Enter your details at https://refund-service.xyz/receive", 1),
    (110, "malicious_url_resource", "Your package cannot be delivered until you confirm payment: https://delivery-payment.xyz/pay", 1),
    (111, "malicious_url_resource", "Verify your identity to avoid account closure: https://identity-check.xyz/verify", 1),
    (112, "malicious_url_resource", "Your card has been temporarily blocked. Unlock it here: https://card-unlock.xyz/login", 1),
    (113, "malicious_url_resource", "Claim your exclusive reward before it expires: https://bonus-claim.xyz/reward", 1),
    (114, "malicious_url_resource", "Update your billing information immediately: https://billing-update.xyz/account", 1),
    (115, "malicious_url_resource", "Your delivery has been placed on hold. Resolve it here: https://shipment-hold.xyz/resolve", 1),

    # ============================================================
    # MALICIOUS - SECURITY (10)
    # ============================================================

    (116, "malicious_security", "Your account has been locked. Verify your identity immediately.", 1),
    (117, "malicious_security", "Unusual activity was detected. Confirm your login now.", 1),
    (118, "malicious_security", "Your password will expire unless you verify your account today.", 1),
    (119, "malicious_security", "Security alert: your account requires immediate verification.", 1),
    (120, "malicious_security", "Your account has been suspended. Restore access now.", 1),
    (121, "malicious_security", "We detected suspicious activity. Confirm your credentials immediately.", 1),
    (122, "malicious_security", "Your security verification failed. Complete it again now.", 1),
    (123, "malicious_security", "Your login has been blocked. Verify your identity to continue.", 1),
    (124, "malicious_security", "Immediate action is required to secure your account.", 1),
    (125, "malicious_security", "Your account protection has expired. Verify now.", 1),

    # ============================================================
    # MALICIOUS - FINANCIAL (10)
    # ============================================================

    (126, "malicious_financial", "Your bank transfer is on hold. Confirm the transaction immediately.", 1),
    (127, "malicious_financial", "A payment could not be processed. Update your billing details now.", 1),
    (128, "malicious_financial", "Your refund is waiting. Verify your bank information to receive it.", 1),
    (129, "malicious_financial", "Your card payment was declined. Confirm your account details.", 1),
    (130, "malicious_financial", "A transaction requires urgent verification.", 1),
    (131, "malicious_financial", "Your account may be charged unless you confirm this payment.", 1),
    (132, "malicious_financial", "Confirm your bank details to complete the transfer.", 1),
    (133, "malicious_financial", "Your payment has been flagged. Verify your information now.", 1),
    (134, "malicious_financial", "An unexpected transaction requires immediate confirmation.", 1),
    (135, "malicious_financial", "Your billing information must be updated immediately.", 1),

    # ============================================================
    # MALICIOUS - DELIVERY (10)
    # ============================================================

    (136, "malicious_delivery", "Your package is on hold. Confirm your address immediately.", 1),
    (137, "malicious_delivery", "Your parcel has an unpaid delivery fee. Pay now to avoid return.", 1),
    (138, "malicious_delivery", "Your shipment cannot be delivered until you verify your details.", 1),
    (139, "malicious_delivery", "The courier needs your information urgently to complete delivery.", 1),
    (140, "malicious_delivery", "Your delivery has failed. Confirm the address to reschedule.", 1),
    (141, "malicious_delivery", "A small customs fee is required before your package can arrive.", 1),
    (142, "malicious_delivery", "Your parcel will be returned unless you confirm delivery details.", 1),
    (143, "malicious_delivery", "Your shipment is waiting for address verification.", 1),
    (144, "malicious_delivery", "Delivery has been suspended. Provide the requested details now.", 1),
    (145, "malicious_delivery", "Your package requires immediate confirmation before dispatch.", 1),

    # ============================================================
    # MALICIOUS - REWARD / PROMOTIONAL (5)
    # ============================================================

    (146, "malicious_reward", "You have won a reward. Claim it immediately by confirming your details.", 1),
    (147, "malicious_reward", "Your exclusive prize expires today. Claim it now.", 1),
    (148, "malicious_reward", "You have been selected for a free reward. Verify your information to receive it.", 1),
    (149, "malicious_reward", "Congratulations! Your bonus is waiting. Confirm your account now.", 1),
    (150, "malicious_reward", "Your limited-time reward is reserved. Complete verification immediately.", 1),
]


def main():
    columns = ["record_id", "category", "message", "label"]

    df = pd.DataFrame(
        examples,
        columns=["record_id", "category", "message", "label"],
    )

    print("=" * 80)
    print("SmishSentinel - V3 Counterexample Augmentation")
    print("=" * 80)

    print(f"\nTotal examples: {len(df)}")
    print(f"Legitimate    : {(df['label'] == 0).sum()}")
    print(f"Smishing      : {(df['label'] == 1).sum()}")

    print("\nCategory distribution:")
    print(df["category"].value_counts().to_string())

    # Internal exact duplicate check
    duplicate_messages = int(df["message"].duplicated().sum())

    print(f"\nInternal duplicate messages: {duplicate_messages}")

    if duplicate_messages:
        raise ValueError("Duplicate messages found in augmentation dataset.")

    # Empty checks
    if df["message"].isna().any() or (df["message"].str.strip() == "").any():
        raise ValueError("Empty messages found.")

    # Label checks
    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Invalid labels found.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT, index=False)

    print("\n" + "=" * 80)
    print(f"Saved: {OUTPUT}")
    print("=" * 80)


if __name__ == "__main__":
    main()