"""Builds the sample handbook in samples/ from the text below: one PDF, one Word file, one web page
and one Markdown file, so the upload path is tested on real formats.

    pip install reportlab && python scripts/make_samples.py

Kaveri Cloudworks is an invented company. Every rule and number was made up for this demo.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "samples"

EXPENSES = [  # one list per PDF page: (style, text)
    [
        ("Title", "Travel and Expense Policy"),
        ("BodyText", "Kaveri Cloudworks, version 3.2. This policy covers what the company pays for when you "
                     "travel or buy something for work, and how to claim it back."),
        ("Heading2", "1. Booking travel"),
        ("BodyText", "Book flights and trains through the travel desk at least 10 days before departure. "
                     "Bookings made later need approval from your department head, because late fares cost "
                     "about twice as much."),
        ("BodyText", "Economy class is the standard for every flight. Premium economy is allowed on flights "
                     "longer than 8 hours. Business class is not reimbursed for any grade."),
        ("BodyText", "For trains, second AC is the standard. First AC is allowed for overnight journeys of "
                     "more than 12 hours."),
    ],
    [
        ("Heading2", "2. Hotels and meals"),
        ("BodyText", "The hotel limit is Rs. 6,500 a night in Bengaluru, Mumbai and Delhi, and Rs. 4,000 a "
                     "night in all other Indian cities. Taxes are not counted towards the limit."),
        ("BodyText", "The daily meal allowance is Rs. 1,200 in India. It is paid as a flat amount, so you do "
                     "not need to keep restaurant bills. If a client or conference provides lunch, claim "
                     "Rs. 800 for that day instead."),
        ("BodyText", "Alcohol is never reimbursed, including at client dinners."),
        ("Heading2", "3. Local transport"),
        ("BodyText", "Use app cabs or public transport. If you drive your own car for work, you can claim "
                     "Rs. 11 per kilometre. Two-wheelers are paid at Rs. 5 per kilometre. The daily trip "
                     "between home and office is not a work trip."),
    ],
    [
        ("Heading2", "4. Claiming money back"),
        ("BodyText", "Submit claims in the finance portal within 30 days of the expense. Claims between 31 and "
                     "60 days old need a reason and approval from the finance controller. Claims older than "
                     "60 days are rejected."),
        ("BodyText", "Attach a receipt for anything above Rs. 500. Below that amount a short description is "
                     "enough."),
        ("BodyText", "Approved claims are paid with the next salary. Claims approved after the 20th of the "
                     "month move to the following month."),
        ("Heading2", "5. Error codes in the finance portal"),
        ("BodyText", "FP-101 means the receipt image is unreadable, so upload a clearer photo. FP-117 means the "
                     "cost centre is closed, so ask your manager for the new one. FP-204 means the same bill "
                     "was already claimed."),
    ],
]

LEAVE = [
    ("Title", "Leave Policy"),
    ("p", "This policy applies to full-time employees of Kaveri Cloudworks. Contractors follow the leave terms "
          "in their own contract."),
    ("Heading 1", "Annual leave"),
    ("p", "Full-time employees get 21 days of annual leave each calendar year. The leave year runs from January "
          "to December. People who join during the year get 1.75 days for each full month left."),
    ("p", "Ask for leave in the HR portal at least 7 days before it starts. For leave of more than 10 working "
          "days, ask 30 days before."),
    ("Heading 1", "Carrying leave over"),
    ("p", "Up to 5 unused days move to the next year. They must be used by 31 March, after which they lapse. "
          "Unused leave is paid out only when you leave the company."),
    ("Heading 1", "Sick leave"),
    ("p", "You get 12 days of paid sick leave a year. Tell your manager before 10 a.m. on the first day. A "
          "doctor's note is needed when you are away for more than 3 days in a row."),
    ("Heading 1", "Parental leave"),
    ("table", [["Who", "Paid leave", "Notice"],
               ["Birth mother", "26 weeks", "8 weeks"],
               ["Partner", "4 weeks", "4 weeks"],
               ["Adoptive parent", "12 weeks", "As early as possible"]]),
    ("Heading 1", "Public holidays"),
    ("p", "The office closes on 10 public holidays a year. The list is published each December. If you work on a "
          "public holiday for an on-call shift, you get one day off in return, to be used within 60 days."),
]

SECURITY = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>IT and Security Guide</title><style>body { font-family: sans-serif }</style></head>
<body>
<nav><a href="/">Home</a> <a href="/hr">HR</a> <a href="/it">IT</a></nav>
<main>
<h1>IT and Security Guide</h1>
<p>For everyone who uses a Kaveri Cloudworks laptop or account.</p>
<h2>Passwords and sign-in</h2>
<p>Passwords must be at least 14 characters long. We do not force regular password changes. You change a
password only when it may have leaked.</p>
<p>Two-step sign-in is required on every account. Use the authenticator app or a hardware key. Codes by SMS
are not accepted.</p>
<h2>Laptops</h2>
<p>Laptops are replaced every 4 years. Disk encryption is on by default and must not be switched off. The
screen locks after 5 minutes.</p>
<h2>Lost or stolen devices</h2>
<p>Report a lost laptop or phone within 2 hours by calling the security desk on extension 4040. The team
wipes the device remotely. A report made in time has no cost for you.</p>
<h2>Working remotely</h2>
<ul>
<li>You can work from home up to 3 days a week. Tuesday and Thursday are office days.</li>
<li>Connect through the company VPN when you open internal systems.</li>
<li>Working from another country is limited to 20 days a year and needs approval from HR and security.</li>
</ul>
<h2>AI tools</h2>
<p>You may use approved AI assistants for work. Never paste customer data, passwords or unreleased source
code into them. The approved list is on the IT portal.</p>
</main>
<footer>Internal use only</footer>
</body>
</html>
"""

SUPPORT = """# Customer Support Playbook

How the support team handles tickets for the Kaveri Sync product.

## Priority levels

- P1: the service is down for all users of a customer. First reply within 15 minutes, day and night.
- P2: a main feature is broken but there is a workaround. First reply within 2 hours during business hours.
- P3: questions and small problems. First reply within 1 business day.

## Refunds

Customers can ask for a full refund within 14 days of buying. After 14 days we refund only unused months of a
yearly plan. Support agents can approve refunds up to Rs. 10,000. Larger refunds go to the support lead.

## Escalation

If a P1 ticket is not solved in 60 minutes, call the on-call engineer. If it is not solved in 4 hours, the
support lead informs the head of engineering and posts an update on the status page every 30 minutes.

## Sync error codes

- KS-4012: the access token has expired. Ask the customer to sign in again.
- KS-4031: the workspace has reached its storage limit. Offer an upgrade or help them delete old versions.
- KS-5003: the sync queue is stuck. Restart the queue from the admin panel, then tell the platform team.

## Data export and deletion

Customers can export their data at any time from the settings page. After an account is closed we keep the data
for 90 days and then delete it for good.
"""


def make_pdf(path: Path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize, styles["BodyText"].leading = 11, 16
    story = []
    for page in EXPENSES:
        for style, text in page:
            story += [Paragraph(text, styles[style]), Spacer(1, 6)]
        story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, title="Travel and Expense Policy", author="Kaveri Cloudworks",
                      invariant=1).build(story[:-1])


def make_docx(path: Path):
    from docx import Document

    doc = Document()
    doc.core_properties.title = "Leave Policy"
    doc.core_properties.author = "Kaveri Cloudworks"
    for style, content in LEAVE:
        if style == "table":
            table = doc.add_table(rows=0, cols=3, style="Table Grid")
            for row in content:
                for cell, text in zip(table.add_row().cells, row, strict=True):
                    cell.text = text
        else:
            doc.add_paragraph(content, style=None if style == "p" else style)
    doc.save(str(path))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_pdf(OUT / "travel-and-expense-policy.pdf")
    make_docx(OUT / "leave-policy.docx")
    (OUT / "it-and-security-guide.html").write_text(SECURITY, encoding="utf-8")
    (OUT / "customer-support-playbook.md").write_text(SUPPORT, encoding="utf-8")
    print("wrote", *sorted(p.name for p in OUT.iterdir()))
