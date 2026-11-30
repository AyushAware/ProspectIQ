Task: Decide whether the cited page supports the claim.
Claim: {claim_text}
Cited page {page} text:
<context page="{page}">
{page_text}
</context>

Return JSON: {"status": "supported" | "unsupported" | "contradicted", "reason": "<one sentence>"}
- supported: the page states the claim, allowing rounding of up to 1%
- unsupported: the page does not contain this information
- contradicted: the page states a different value or the opposite fact
Judge only against this page. Do not use outside knowledge.
