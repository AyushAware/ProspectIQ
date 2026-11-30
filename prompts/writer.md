Task: Write a due-diligence report in Markdown from the verified data below. Do not add facts.
Company: {company}
Verified claims: {supported_claims}
Financials and ratios (computed in code): {financials_table} {ratios}
Risks: {risks}
Red flags: {red_flags}
Unverified claims (list separately): {unsupported_claims}

Sections, in order: 1. Snapshot (5 bullet facts) 2. Business overview 3. Financial performance (include the provided table as-is) 4. Key risks 5. Red flags 6. Items needing manual review 7. Disclaimer: "This report summarizes the prospectus and is not investment advice."
Cite every fact inline as [p. N]. Neutral tone; no buy/sell language.
Return JSON: {"report_md": "<the Markdown report>"}
