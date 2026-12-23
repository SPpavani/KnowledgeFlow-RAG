"""Regenerate the synthetic sample data in data/ (fictional company: Orbit Labs).

    python scripts/generate_sample_data.py

Needs `fpdf2` (listed in requirements-dev.txt). The PDF is written uncompressed with a core font so the
file is plain ASCII and diff-friendly.
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

from fpdf import FPDF

DATA = Path(__file__).resolve().parent.parent / "data"

POLICY = [
    ("Orbit Labs Employee Policy Handbook", None),
    ("1. Annual leave", "Full-time employees receive 24 days of paid annual leave per calendar year. Leave must be "
     "requested at least 5 working days in advance through the HR portal and approved by the line manager. "
     "Up to 5 unused days can be carried over to the next year; the rest expire on 31 March."),
    ("2. Sick leave", "Employees get 10 paid sick days per year. A medical certificate is required for absences "
     "longer than 3 consecutive days. Sick leave does not carry over."),
    ("3. Parental leave", "Primary caregivers receive 26 weeks of paid parental leave. Secondary caregivers "
     "receive 4 weeks. Leave can start up to 4 weeks before the expected date of birth or adoption."),
    ("4. Remote work", "Orbit Labs follows a hybrid model: employees may work remotely up to 3 days per week. "
     "Everyone is expected in the office on Tuesdays and Thursdays. Working from another country for more than "
     "14 days in a year needs written approval from HR and the manager."),
    ("5. Expense reimbursement", "Business expenses must be submitted within 30 days of purchase through the "
     "expense tool. Receipts are mandatory for any expense above INR 500. Reimbursement is paid with the next "
     "monthly payroll. Alcohol and personal travel are not reimbursable."),
    ("6. Learning budget", "Each employee has an annual learning budget of INR 50,000 for courses, books and "
     "conferences. Unused budget does not roll over. Requests above INR 20,000 need director approval."),
    ("7. Information security", "Company laptops must use full-disk encryption and a screen lock of 5 minutes or "
     "less. Passwords must be at least 14 characters and managed with the company password manager. Any lost "
     "device or suspected security incident must be reported to the security team within 24 hours."),
    ("8. Notice period", "The standard notice period is 60 days for employees and 30 days during probation. "
     "Probation lasts 6 months for all new joiners."),
]

FAQ = [
    ("How do I reset my Orbit Notes password?", "Choose Forgot password on the sign-in page and follow the link sent to your email. The link works for 30 minutes."),
    ("Is there an offline mode?", "Yes. Orbit Notes keeps the last 30 days of notes available offline on desktop and mobile. Changes sync when you reconnect."),
    ("How many devices can I use with one account?", "Free accounts can sign in on 2 devices. Pro accounts can use up to 5 devices at the same time."),
    ("How much does Orbit Notes Pro cost?", "Pro costs INR 399 per month or INR 3,999 per year. Students get 50 percent off with a valid college email."),
    ("Can I export my notes?", "Yes. Open Settings, then Data, then Export. You can export to Markdown or PDF. Exports of large workspaces are emailed as a download link."),
    ("What file types can I attach to a note?", "You can attach images, PDFs and audio files up to 25 MB each. Pro accounts can attach files up to 200 MB."),
    ("Does Orbit Notes support end-to-end encryption?", "Notes marked as Private are end-to-end encrypted. Other notes are encrypted in transit and at rest."),
    ("How do I share a notebook with my team?", "Open the notebook, choose Share and enter their email addresses. You can give each person view or edit access."),
    ("How do I delete my account?", "Go to Settings, then Account, then Delete account. Deletion is permanent after 14 days, during which you can still restore it."),
    ("Is there a Linux app?", "Linux is supported through an AppImage and a Snap package. A Flatpak build is planned."),
    ("How do I contact support?", "Email help@orbitlabs.example or use the in-app chat. Pro customers get replies within 4 working hours."),
    ("Why did my sync fail?", "Check your internet connection and make sure you are on version 2.3 or later. If the problem continues, sign out and back in to refresh your session."),
]


def write_pdf() -> None:
    pdf = FPDF()
    pdf.set_compression(False)
    pdf.set_creation_date(datetime(2026, 1, 1))
    pdf.set_title("Orbit Labs Employee Policy Handbook")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    for heading, body in POLICY:
        if body is None:
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 10, heading, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)
            continue
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)
    raw = bytes(pdf.output())
    # fpdf2 writes a 4-byte binary-marker comment on line 2. It is optional, so swap it for ASCII of the
    # same length (offsets stay valid) to keep the whole file plain text.
    raw = raw.replace(raw[10:14], b"ORBT", 1) if all(c >= 128 for c in raw[10:14]) else raw
    (DATA / "company_policy.pdf").write_bytes(raw)


def write_csv() -> None:
    with open(DATA / "product_faq.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question", "answer"])
        w.writerows(FAQ)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    write_pdf()
    write_csv()
    print("wrote data/company_policy.pdf and data/product_faq.csv")
