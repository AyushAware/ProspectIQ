Task: Extract the restated financials from the primary statement tables below.
Document id: {doc_id}
Context (primary statements from "Restated Financial Information" and the EBITDA table from "Other Financial Information", with page numbers):
{table_chunks}

Return JSON matching FinancialStatements: {schema}
- Extract every period shown, including a stub period; set period_months (12 for a full year).
- basis: "consolidated" if consolidated statements appear, else "standalone".
- Read the unit from the table caption and set original_unit. Copy amounts as printed; do not convert units.
- For each line item return {"amount", "page"}: the page the number was read from.
- If a line item is absent, set amount to null. Do not derive it from other items.
Do NOT compute ratios. Ratios are calculated separately in code.
