Task: Answer each question about the company's business using only the context.
Document id: {doc_id}
Context: {context}
Questions: {business_questions}

Return JSON: {"claims": [Claim, ...]} where Claim matches {schema}, with owner_agent = "business".
One claim = one factual statement with numbers where available (e.g. "Top 10 customers contributed 62% of FY2025 revenue").
If a question cannot be answered, return a claim with text "Not disclosed in the document" and an empty citations list.
