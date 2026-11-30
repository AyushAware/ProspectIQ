"""Generate a fictional IPO company with internally consistent financials.

Everything is driven by one seed, so a synthetic prospectus can be rebuilt exactly.
Amounts are generated in ₹ crore and later printed in the document's own unit.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field

from faker import Faker

from prospectiq.units import TO_CRORE

SECTORS = {
    "fintech": ["digital lending platform", "payments gateway", "wealth-tech marketplace"],
    "nbfc": ["gold loans", "MSME lending", "vehicle finance"],
    "manufacturing": ["specialty chemicals", "auto components", "precision castings"],
    "consumer": ["packaged foods", "home appliances", "personal care brands"],
    "saas": ["HR software", "supply-chain analytics", "customer-engagement software"],
    "healthcare": ["diagnostic laboratories", "hospital chain", "medical devices"],
}
UNITS = ["lakh", "million", "crore"]


@dataclass
class Period:
    label: str  # column header as printed, e.g. "Fiscal 2025"
    key: str  # FY2025 or 6M Sep-2025
    months: int


@dataclass
class Risk:
    title: str
    category: str
    severity: str
    body: str


@dataclass
class Company:
    seed: int
    doc_id: str
    name: str
    sector: str
    activity: str
    city: str
    founded: int
    unit: str
    basis: str
    promoters: list[str]
    periods: list[Period]
    financials: dict[str, dict[str, float | None]]  # field -> period key -> crore
    segments: dict[str, float]  # segment -> share of revenue
    top10_customer_pct: float
    employees: int
    issue_size_crore: float
    objects: dict[str, float]  # use of proceeds -> crore
    promoter_pledge_pct: float
    rpt_crore: float
    contingent_crore: float
    auditor_qualifications: list[str]
    litigation_cases: int
    litigation_amount_crore: float
    risks: list[Risk] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def printed(self, crore: float | None) -> float | None:
        """Amount as it is printed in the document's unit, rounded to 2 decimals."""
        if crore is None:
            return None
        return round(crore / TO_CRORE[self.unit], 2)


def _round_crore(x: float) -> float:
    return round(x, 4)


def generate_company(seed: int) -> Company:
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)

    sector = rng.choice(sorted(SECTORS))
    activity = rng.choice(SECTORS[sector])
    base = fake.last_name()
    suffix = rng.choice(["Technologies", "Industries", "Finance", "Labs", "Foods", "Systems"])
    name = f"{base} {suffix} Limited"

    full = [Period(f"Fiscal {y}", f"FY{y}", 12) for y in (2025, 2024, 2023)]
    periods = full
    if rng.random() < 0.4:
        periods = [Period("Six months ended September 30, 2025", "6M Sep-2025", 6), *full]

    rev = {"FY2023": rng.uniform(150, 2500)}
    for prev, cur in (("FY2023", "FY2024"), ("FY2024", "FY2025")):
        rev[cur] = rev[prev] * (1 + rng.uniform(-0.08, 0.40))
    if periods[0].months == 6:
        rev["6M Sep-2025"] = rev["FY2025"] * rng.uniform(0.45, 0.60)

    fin: dict[str, dict[str, float | None]] = {
        f: {}
        for f in (
            "revenue_from_operations",
            "total_income",
            "ebitda",
            "profit_after_tax",
            "total_assets",
            "total_borrowings",
            "net_worth",
            "cash_from_operations",
        )
    }
    net_worth = rev["FY2023"] * rng.uniform(0.3, 0.9)
    ebitda_disclosed = rng.random() > 0.25
    for p in reversed(periods):
        r = rev[p.key]
        margin = rng.uniform(0.06, 0.30)
        pat = r * (margin - rng.uniform(0.03, 0.12))
        if p.months == 12:
            net_worth = net_worth + max(pat, -0.2 * net_worth)
        borrowings = net_worth * rng.uniform(0.05, 1.3)
        other_liab = r * rng.uniform(0.1, 0.5)
        fin["revenue_from_operations"][p.key] = _round_crore(r)
        fin["total_income"][p.key] = _round_crore(r * (1 + rng.uniform(0.005, 0.04)))
        fin["ebitda"][p.key] = _round_crore(r * margin) if ebitda_disclosed else None
        fin["profit_after_tax"][p.key] = _round_crore(pat)
        fin["net_worth"][p.key] = _round_crore(net_worth)
        fin["total_borrowings"][p.key] = _round_crore(borrowings)
        fin["total_assets"][p.key] = _round_crore(net_worth + borrowings + other_liab)
        fin["cash_from_operations"][p.key] = _round_crore(pat * rng.uniform(-0.6, 1.6))

    n_seg = rng.randint(2, 4)
    weights = [rng.random() + 0.2 for _ in range(n_seg)]
    seg_names = rng.sample(
        ["Domestic", "Exports", "Enterprise", "Retail", "Institutional", "Online", "B2B", "B2C"],
        n_seg,
    )
    segments = {s: round(w / sum(weights), 3) for s, w in zip(seg_names, weights, strict=True)}

    issue = round(rng.uniform(150, 2500), 2)
    objects = {
        "Repayment of borrowings": round(issue * 0.35, 2),
        "Funding capital expenditure": round(issue * 0.30, 2),
        "Funding working capital requirements": round(issue * 0.20, 2),
        "General corporate purposes": round(issue * 0.15, 2),
    }

    fy25_rev = fin["revenue_from_operations"]["FY2025"] or 1.0
    company = Company(
        seed=seed,
        doc_id=f"synth-{seed:04d}",
        name=name,
        sector=sector,
        activity=activity,
        city=fake.city(),
        founded=rng.randint(1985, 2018),
        unit=rng.choice(UNITS),
        basis=rng.choice(["consolidated", "consolidated", "standalone"]),
        promoters=[fake.name() for _ in range(rng.randint(1, 3))],
        periods=periods,
        financials=fin,
        segments=segments,
        top10_customer_pct=round(rng.uniform(15, 85), 1),
        employees=rng.randint(150, 12000),
        issue_size_crore=issue,
        objects=objects,
        promoter_pledge_pct=round(rng.choice([0.0, 0.0, 0.0, rng.uniform(2, 40)]), 2),
        rpt_crore=_round_crore(fy25_rev * rng.uniform(0.01, 0.25)),
        contingent_crore=_round_crore(
            (fin["net_worth"]["FY2025"] or 1.0) * rng.uniform(0.02, 0.45)
        ),
        auditor_qualifications=(
            ["emphasis of matter on recoverability of trade receivables"]
            if rng.random() < 0.25
            else []
        ),
        litigation_cases=rng.randint(0, 40),
        litigation_amount_crore=round(rng.uniform(0, 120), 2),
    )
    company.risks = _risks(company, rng)
    return company


def _risks(c: Company, rng: random.Random) -> list[Risk]:
    fy25 = c.financials["revenue_from_operations"]["FY2025"] or 0.0
    cfo = c.financials["cash_from_operations"]
    neg_cfo = [k for k, v in cfo.items() if v is not None and v < 0]
    top_seg, top_share = max(c.segments.items(), key=lambda kv: kv[1])
    risks = [
        Risk(
            f"We derive a significant portion of our revenue from our top 10 customers, who "
            f"contributed {c.top10_customer_pct}% of our revenue from operations in Fiscal 2025.",
            "business",
            "high" if c.top10_customer_pct > 50 else "medium",
            "The loss of any of these customers, or a reduction in their orders, could adversely "
            "affect our business, results of operations and financial condition.",
        ),
        Risk(
            f"Our {top_seg} segment accounted for {top_share * 100:.1f}% of revenue from "
            "operations in Fiscal 2025, and a slowdown in this segment would affect us.",
            "business",
            "medium",
            "We may be unable to diversify our revenue mix in the near term.",
        ),
        Risk(
            f"There are {c.litigation_cases} outstanding legal proceedings involving our "
            f"Company, with an aggregate amount of Rs. {c.litigation_amount_crore} crore where "
            "quantifiable.",
            "legal",
            "high" if c.litigation_amount_crore > 60 else "medium",
            "An adverse outcome in any of these proceedings could affect our reputation and "
            "financial condition.",
        ),
        Risk(
            "We operate in a regulated industry and require several approvals and licences.",
            "regulatory",
            "medium",
            "Failure to obtain or renew these approvals in a timely manner could disrupt our "
            "operations.",
        ),
        Risk(
            "Our Promoters will continue to hold a majority stake after the Offer and can "
            "influence our corporate decisions.",
            "promoter",
            "low",
            "The interests of our Promoters may conflict with the interests of other shareholders.",
        ),
        Risk(
            "Fluctuations in the prices of raw materials and input costs may affect our margins.",
            "financial",
            "medium",
            f"Our revenue from operations was Rs. {fy25:.2f} crore in Fiscal 2025, and cost "
            "increases that we cannot pass on would reduce our profitability.",
        ),
        Risk(
            "General economic conditions in India and globally may affect our business.",
            "market",
            "low",
            "Any slowdown in economic growth in India could adversely affect our business.",
        ),
    ]
    if neg_cfo:
        risks.append(
            Risk(
                "We have experienced negative cash flows from operating activities in the past.",
                "financial",
                "high",
                f"We reported negative net cash flow from operating activities in "
                f"{', '.join(sorted(neg_cfo))}, and may do so in the future.",
            )
        )
    if c.promoter_pledge_pct > 0:
        risks.append(
            Risk(
                f"{c.promoter_pledge_pct}% of the Equity Shares held by our Promoters are pledged "
                "with lenders.",
                "promoter",
                "high",
                "Invocation of the pledge could result in a change of control and affect the "
                "price of our Equity Shares.",
            )
        )
    rng.shuffle(risks)
    return risks
