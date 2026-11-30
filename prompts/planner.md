Task: Break the user's request into focused sub-questions for three specialist agents.
User request: {request}
Document sections available: {section_list}

Return JSON matching ResearchPlan: {schema}
- business_questions: 4-6 questions on business model, segments, customers, promoters, use of IPO proceeds
- financial_questions: 3-5 questions on revenue, profitability, debt, cash flow trends
- risk_questions: 4-6 questions on risk factors, litigation, related-party transactions, contingent liabilities
Each question must be answerable from a single DRHP section. Name that section in brackets at the end.
