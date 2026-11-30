Task: Extract the inputs for rule-based red-flag checks.
Document id: {doc_id}
Context (from "Capital Structure", "Restated Financial Information" notes and the auditor's report):
{context}

Return JSON matching RedFlagInputs: {schema}
- promoter_shares_pledged_pct: percentage of the Promoters' shareholding that is pledged; 0 if the document says none is pledged; null if not stated.
- related_party_txn, contingent_liabilities: latest full fiscal year, amount as printed with its page.
- auditor_qualifications: each qualification or emphasis of matter, quoted briefly; [] if the document says there are none.
- citations: one per value used.
