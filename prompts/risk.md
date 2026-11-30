Task: Identify the 10 most material risks for an investor.
Document id: {doc_id}
Context (from "Risk Factors" and "Outstanding Litigation"):
{context}
Questions to cover: {risk_questions}

Return JSON: {"risks": [Risk, ...]} where Risk matches {schema}
Severity guide:
- high: could threaten solvency, licence, or more than 20% of revenue; or involves promoters in criminal or regulatory proceedings
- medium: material to margins or growth but not existential
- low: generic industry or macro risk
Skip boilerplate risks that appear in every prospectus (e.g. "general economic conditions") unless the document gives company-specific numbers.
Rank by severity, then by quantified impact.
