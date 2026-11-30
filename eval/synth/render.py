"""Render a synthetic company as a DRHP-style PDF and record ground truth.

The PDF follows the SEBI section order, prints amounts in the company's unit with
Indian digit grouping, and numbers pages like a real offer document (roman numerals
for front matter, then 1, 2, 3...). After rendering, the PDF is read back to record
the exact page of every value and fact, so labels are known by construction.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from eval.synth.company import Company
from prospectiq.units import TO_CRORE

FRONT_MATTER_PAGES = 3
UNIT_CAPTION = {
    "lakh": "(Rs. in lakhs, unless otherwise stated)",
    "million": "(Rs. in million, unless otherwise stated)",
    "crore": "(Rs. in crore, unless otherwise stated)",
}
ROMAN = ["i", "ii", "iii", "iv", "v"]

# Row labels as they appear in restated statements; the second item is the schema field.
PNL_ROWS = [
    ("Revenue from operations", "revenue_from_operations"),
    ("Other income", None),
    ("Total income", "total_income"),
    ("Total expenses", None),
    ("Restated profit/(loss) for the year/period", "profit_after_tax"),
]
BS_ROWS = [
    ("Total assets", "total_assets"),
    ("Total equity (Net worth)", "net_worth"),
    ("Total borrowings", "total_borrowings"),
    ("Total liabilities", None),
]
CF_ROWS = [
    ("Net cash flow from/(used in) operating activities", "cash_from_operations"),
    ("Net cash flow from/(used in) investing activities", None),
    ("Net cash flow from/(used in) financing activities", None),
]
EBITDA_ROWS = [("EBITDA", "ebitda"), ("EBITDA margin (%)", None)]

FILLER = [
    "The industry in which we operate is characterised by intense competition and evolving "
    "customer preferences.",
    "Our ability to grow depends on our capacity to attract and retain qualified personnel.",
    "We believe that our long-standing relationships with suppliers give us a competitive edge.",
    "The demand for our products is linked to discretionary spending and economic activity.",
    "We continue to invest in technology to improve efficiency and customer experience.",
    "Changes in tax laws and government policies may affect the industry as a whole.",
    "Our board of directors oversees risk management through a dedicated committee.",
    "We have implemented quality control processes across our facilities and offices.",
    "Seasonality in demand may cause our quarterly results to fluctuate.",
    "We rely on third-party logistics providers for a part of our distribution network.",
    "Industry estimates in this section are based on a commissioned report and have not been "
    "independently verified.",
    "Our management team has significant experience in the sector and in scaling operations.",
]


@dataclass
class Fact:
    id: str
    section: str
    sentence: str  # appears verbatim in the PDF
    question: str
    answer: str


def fmt_amount(value: float | None, unit: str) -> str:
    if value is None:
        return "-"
    negative = value < 0
    whole, frac = f"{abs(value):.2f}".split(".")
    if unit == "million":
        grouped = f"{int(whole):,}"
    else:  # Indian grouping: last 3 digits, then pairs
        head, tail = whole[:-3], whole[-3:]
        pairs = []
        while len(head) > 2:
            pairs.insert(0, head[-2:])
            head = head[:-2]
        grouped = ",".join([p for p in [head, *pairs] if p] + [tail]) if head or pairs else tail
    text = f"{grouped}.{frac}"
    return f"({text})" if negative else text


class Renderer:
    def __init__(self, company: Company):
        self.c = company
        self.rng = random.Random(company.seed * 7919)
        ss = getSampleStyleSheet()
        self.h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=15, spaceAfter=8)
        self.h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11.5, spaceAfter=4)
        self.body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
        self.small = ParagraphStyle("small", parent=self.body, fontSize=8.5, leading=11)
        self.facts: list[Fact] = []

    # ---- helpers -------------------------------------------------------------------------
    def p(self, text: str) -> Paragraph:
        return Paragraph(text, self.body)

    def filler(self, n: int) -> list[Paragraph]:
        out = []
        for _ in range(n):
            out.append(self.p(" ".join(self.rng.sample(FILLER, k=5))))
        return out

    def fact(self, fid: str, section: str, sentence: str, question: str, answer: str) -> Paragraph:
        self.facts.append(Fact(fid, section, sentence, question, answer))
        return self.p(sentence)

    def amount(self, crore: float | None) -> str:
        return fmt_amount(self.c.printed(crore), self.c.unit)

    def table(self, title: str, rows: list[tuple[str, str | None]]) -> KeepTogether:
        c = self.c
        head_style = ParagraphStyle(
            "th", parent=self.small, fontName="Helvetica-Bold", fontSize=7.5, leading=9
        )
        header = [Paragraph(x, head_style) for x in ["Particulars", *[p.label for p in c.periods]]]
        data: list[list] = [header]
        for label, field in rows:
            line = [label]
            for period in c.periods:
                if field is not None:
                    line.append(self.amount(c.financials[field].get(period.key)))
                elif label == "EBITDA margin (%)":
                    e = c.financials["ebitda"].get(period.key)
                    r = c.financials["revenue_from_operations"].get(period.key)
                    line.append(f"{100 * e / r:.2f}" if e is not None and r else "-")
                else:
                    line.append(self.amount(self.rng.uniform(5, 400)))
            data.append(line)
        widths = [62 * mm] + [(170 - 62) * mm / len(c.periods)] * len(c.periods)
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )
        kind = "Consolidated" if c.basis == "consolidated" else "Standalone"
        return KeepTogether(
            [
                Paragraph(f"Restated {kind} {title}", self.h2),
                Paragraph(UNIT_CAPTION[c.unit], self.small),
                Spacer(1, 3),
                t,
                Spacer(1, 10),
            ]
        )

    # ---- sections ------------------------------------------------------------------------
    def story(self) -> list:
        c = self.c
        s: list = []
        s += [
            Spacer(1, 60 * mm),
            Paragraph("DRAFT RED HERRING PROSPECTUS", self.h1),
            Paragraph(c.name.upper(), self.h1),
            self.p(f"Registered office: {c.city}, India. Incorporated in {c.founded}."),
            self.p(
                f"Initial public offering of equity shares aggregating up to Rs. "
                f"{c.issue_size_crore} crore."
            ),
            PageBreak(),
            Paragraph("DEFINITIONS AND ABBREVIATIONS", self.h1),
            *self.filler(4),
            PageBreak(),
            Paragraph("TABLE OF CONTENTS", self.h1),
            *[
                self.p(x)
                for x in (
                    "Summary of the Offer Document",
                    "Risk Factors",
                    "Industry Overview",
                    "Our Business",
                    "Our Management",
                    "Our Promoters",
                    "Capital Structure",
                    "Objects of the Offer",
                    "Restated Financial Information",
                    "Other Financial Information",
                    "Management's Discussion and Analysis",
                    "Outstanding Litigation and Material Developments",
                )
            ],
            PageBreak(),
        ]
        top_seg, top_share = max(c.segments.items(), key=lambda kv: kv[1])
        s += [
            Paragraph("SUMMARY OF THE OFFER DOCUMENT", self.h1),
            self.fact(
                "summary_activity",
                "Summary of the Offer Document",
                f"{c.name} is engaged in the business of {c.activity} and was incorporated "
                f"in {c.founded}.",
                f"What business is {c.name} engaged in?",
                c.activity,
            ),
            self.fact(
                "summary_issue",
                "Summary of the Offer Document",
                f"The Offer comprises a fresh issue of equity shares aggregating up to Rs. "
                f"{c.issue_size_crore} crore.",
                "What is the size of the fresh issue?",
                f"Rs. {c.issue_size_crore} crore",
            ),
            *self.filler(2),
            PageBreak(),
            Paragraph("RISK FACTORS", self.h1),
            self.p(
                "An investment in equity shares involves a high degree of risk. Investors "
                "should carefully consider all the information in this Draft Red Herring "
                "Prospectus, including the risks described below."
            ),
        ]
        for i, risk in enumerate(c.risks, start=1):
            s += [Paragraph(f"{i}. {risk.title}", self.h2), self.p(risk.body), *self.filler(1)]
        s += [
            PageBreak(),
            Paragraph("INDUSTRY OVERVIEW", self.h1),
            *self.filler(8),
            PageBreak(),
            Paragraph("OUR BUSINESS", self.h1),
            self.fact(
                "business_employees",
                "Our Business",
                f"As of March 31, 2025, we had {c.employees} permanent employees.",
                "How many permanent employees did the company have as of March 31, 2025?",
                str(c.employees),
            ),
            self.fact(
                "business_customers",
                "Our Business",
                f"Our top 10 customers contributed {c.top10_customer_pct}% of our revenue "
                "from operations in Fiscal 2025.",
                "What share of revenue came from the top 10 customers in Fiscal 2025?",
                f"{c.top10_customer_pct}%",
            ),
            self.fact(
                "business_segment",
                "Our Business",
                f"Our largest segment, {top_seg}, contributed {top_share * 100:.1f}% of "
                "revenue from operations in Fiscal 2025.",
                "Which is the largest business segment by revenue?",
                top_seg,
            ),
            *self.filler(5),
            PageBreak(),
            Paragraph("OUR MANAGEMENT", self.h1),
            *self.filler(4),
            PageBreak(),
            Paragraph("OUR PROMOTERS", self.h1),
            self.fact(
                "promoters",
                "Our Promoters",
                f"The Promoters of our Company are {', '.join(c.promoters)}.",
                "Who are the promoters of the company?",
                ", ".join(c.promoters),
            ),
            *self.filler(2),
            PageBreak(),
            Paragraph("CAPITAL STRUCTURE", self.h1),
        ]
        if c.promoter_pledge_pct > 0:
            pledge = (
                f"As on the date of this Draft Red Herring Prospectus, "
                f"{c.promoter_pledge_pct}% of the Equity Shares held by our Promoters are "
                "pledged."
            )
            answer = f"{c.promoter_pledge_pct}%"
        else:
            pledge = (
                "As on the date of this Draft Red Herring Prospectus, none of the Equity "
                "Shares held by our Promoters are pledged."
            )
            answer = "None"
        s += [
            self.fact(
                "pledge",
                "Capital Structure",
                pledge,
                "What percentage of promoter shares is pledged?",
                answer,
            ),
            *self.filler(2),
            PageBreak(),
            Paragraph("OBJECTS OF THE OFFER", self.h1),
            *[
                self.fact(
                    f"object_{i}",
                    "Objects of the Offer",
                    f"We propose to utilise Rs. {amt} crore from the Net Proceeds towards "
                    f"{obj.lower()}.",
                    f"How much of the proceeds will be used for {obj.lower()}?",
                    f"Rs. {amt} crore",
                )
                for i, (obj, amt) in enumerate(c.objects.items())
            ],
            PageBreak(),
            Paragraph("RESTATED FINANCIAL INFORMATION", self.h1),
            self.table("Statement of Profit and Loss", PNL_ROWS),
            self.table("Statement of Assets and Liabilities", BS_ROWS),
            self.table("Statement of Cash Flows", CF_ROWS),
            self.fact(
                "rpt",
                "Restated Financial Information",
                f"Related party transactions aggregated to Rs. "
                f"{fmt_amount(c.printed(c.rpt_crore), c.unit)} {c.unit} in Fiscal 2025.",
                "What was the value of related party transactions in Fiscal 2025?",
                f"Rs. {fmt_amount(c.printed(c.rpt_crore), c.unit)} {c.unit}",
            ),
            self.fact(
                "contingent",
                "Restated Financial Information",
                f"Contingent liabilities not provided for as at March 31, 2025 amounted to "
                f"Rs. {fmt_amount(c.printed(c.contingent_crore), c.unit)} {c.unit}.",
                "What were the contingent liabilities as at March 31, 2025?",
                f"Rs. {fmt_amount(c.printed(c.contingent_crore), c.unit)} {c.unit}",
            ),
            self.fact(
                "auditor",
                "Restated Financial Information",
                (
                    "The statutory auditors have included an "
                    f"{c.auditor_qualifications[0]} in their report."
                )
                if c.auditor_qualifications
                else "There are no qualifications in the auditor's report on the "
                "Restated Financial Information.",
                "Has the auditor included any qualification or emphasis of matter?",
                c.auditor_qualifications[0] if c.auditor_qualifications else "None",
            ),
            PageBreak(),
            Paragraph("OTHER FINANCIAL INFORMATION", self.h1),
        ]
        if c.financials["ebitda"].get(c.periods[0].key) is not None:
            s.append(self.table("Key Performance Indicators", EBITDA_ROWS))
        else:
            s.append(
                self.p(
                    "Accounting ratios required under the SEBI ICDR Regulations are set out below."
                )
            )
        s += [
            *self.filler(2),
            PageBreak(),
            Paragraph(
                "MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND "
                "RESULTS OF OPERATIONS",
                self.h1,
            ),
            *self.filler(6),
            PageBreak(),
            Paragraph("OUTSTANDING LITIGATION AND MATERIAL DEVELOPMENTS", self.h1),
            self.fact(
                "litigation",
                "Outstanding Litigation",
                f"There are {c.litigation_cases} outstanding legal proceedings involving our "
                f"Company, with an aggregate amount of Rs. {c.litigation_amount_crore} crore.",
                "How many outstanding legal proceedings involve the company?",
                str(c.litigation_cases),
            ),
            *self.filler(2),
        ]
        return s

    def footer(self, canvas, doc) -> None:
        n = canvas.getPageNumber()
        label = ROMAN[n - 1] if n <= FRONT_MATTER_PAGES else str(n - FRONT_MATTER_PAGES)
        canvas.setFont("Helvetica", 8)
        canvas.drawCentredString(A4[0] / 2, 12 * mm, label)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build(company: Company, out_dir: Path) -> tuple[Path, Path]:
    """Render the PDF and write `<doc_id>.truth.json` beside it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{company.doc_id}.pdf"
    r = Renderer(company)
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        title=company.name,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=22 * mm,
    )
    doc.build(r.story(), onFirstPage=r.footer, onLaterPages=r.footer)

    pages = [_norm(p.get_text()) for p in pymupdf.open(pdf_path)]

    def page_of(snippet: str) -> int:
        target = _norm(snippet)
        for i, text in enumerate(pages, start=1):
            if target in text:
                return i
        raise ValueError(f"{company.doc_id}: text not found in PDF: {snippet[:60]!r}")

    kind = "Consolidated" if company.basis == "consolidated" else "Standalone"
    table_page = {
        "pnl": page_of(f"Restated {kind} Statement of Profit and Loss"),
        "bs": page_of(f"Restated {kind} Statement of Assets and Liabilities"),
        "cf": page_of(f"Restated {kind} Statement of Cash Flows"),
    }
    ebitda_disclosed = company.financials["ebitda"].get(company.periods[0].key) is not None
    if ebitda_disclosed:
        table_page["kpi"] = page_of(f"Restated {kind} Key Performance Indicators")
    field_table = {f: "pnl" for _, f in PNL_ROWS if f} | {f: "bs" for _, f in BS_ROWS if f}
    field_table |= {f: "cf" for _, f in CF_ROWS if f} | {"ebitda": "kpi"}

    fields = []
    for field, by_period in company.financials.items():
        for period in company.periods:
            crore = by_period.get(period.key)
            printed = company.printed(crore)
            fields.append(
                {
                    "period": period.key,
                    "period_months": period.months,
                    "field": field,
                    "printed_amount": printed,
                    "value_crore": round(printed * TO_CRORE[company.unit], 6)
                    if printed is not None
                    else None,
                    "page": table_page.get(field_table[field]) if printed is not None else None,
                }
            )

    section_heads = [
        "SUMMARY OF THE OFFER DOCUMENT",
        "RISK FACTORS",
        "INDUSTRY OVERVIEW",
        "OUR BUSINESS",
        "OUR MANAGEMENT",
        "OUR PROMOTERS",
        "CAPITAL STRUCTURE",
        "OBJECTS OF THE OFFER",
        "RESTATED FINANCIAL INFORMATION",
        "OTHER FINANCIAL INFORMATION",
        "MANAGEMENT'S DISCUSSION AND ANALYSIS",
        "OUTSTANDING LITIGATION AND MATERIAL DEVELOPMENTS",
    ]
    starts = []
    for head in section_heads:
        for i, text in enumerate(pages, start=1):
            if i > FRONT_MATTER_PAGES and head in text[: len(head) + 12]:
                starts.append((head, i))
                break

    truth = {
        "doc_id": company.doc_id,
        "company": company.name,
        "sector": company.sector,
        "unit": company.unit,
        "basis": company.basis,
        "page_count": len(pages),
        "front_matter_pages": FRONT_MATTER_PAGES,
        "periods": [{"key": p.key, "label": p.label, "months": p.months} for p in company.periods],
        "fields": fields,
        "red_flags": {
            "promoter_pledge_pct": company.promoter_pledge_pct,
            "rpt_crore": round(company.printed(company.rpt_crore) * TO_CRORE[company.unit], 6),
            "contingent_crore": round(
                company.printed(company.contingent_crore) * TO_CRORE[company.unit], 6
            ),
            "auditor_qualifications": company.auditor_qualifications,
        },
        "sections": [{"section": h, "start_page": p} for h, p in starts],
        "facts": [{**f.__dict__, "page": page_of(f.sentence)} for f in r.facts],
        "risks": [r_.__dict__ for r_ in company.risks],
        "spec": company.to_dict(),
    }
    truth_path = out_dir / f"{company.doc_id}.truth.json"
    truth_path.write_text(json.dumps(truth, indent=2))
    return pdf_path, truth_path
