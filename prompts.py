"""Prompt templates for LLM-powered financial analysis."""

EXTRACT_FINANCIALS_PROMPT = """Given the following financial statement text from a 10-K filing, extract these specific metrics into a JSON object:

Metrics to extract: {metrics_list}

For each metric, provide:
- "value": the numerical value in millions USD (use null if not found)
- "source_text": the exact text snippet (max 50 chars) where you found it

Return ONLY valid JSON in this format:
{{
  "metric_name": {{"value": 12345.6, "source_text": "Revenue was $12.3 billion..."}},
  ...
}}

Rules:
- Convert all values to millions USD
- Do NOT estimate or calculate derived values
- If a metric is explicitly stated, extract it; if not, set value to null
- For EPS, use the dollar value (not millions)

Financial statement text:
{text}"""

ANALYZE_RISK_FACTORS_PROMPT = """Analyze the following risk factors section from a 10-K filing.

For each significant risk factor, provide:
- "category": one of [market_risk, operational_risk, regulatory_risk, financial_risk, competitive_risk, technology_risk]
- "severity": one of [high, medium, low]
- "summary": one sentence summary
- "is_novel": boolean — true if this risk is unusual or specific to this company (not a boilerplate disclosure)

Return ONLY valid JSON as a list:
[
  {{"category": "...", "severity": "...", "summary": "...", "is_novel": true/false}},
  ...
]

Limit to the top 10 most significant risks.

Risk factors text:
{text}"""

ANALYZE_MDNA_PROMPT = """Analyze this Management Discussion & Analysis (MD&A) section from a 10-K filing.

Extract the following in JSON format:
{{
  "key_business_drivers": ["driver1", "driver2", ...],
  "management_outlook": {{
    "stance": "bullish" | "neutral" | "bearish",
    "evidence": "supporting quote or reasoning"
  }},
  "headwinds": ["headwind1", ...],
  "tailwinds": ["tailwind1", ...],
  "capital_allocation": ["priority1", ...],
  "accounting_changes": ["change1", ...] or []
}}

Return ONLY valid JSON.

MD&A text:
{text}"""

EARNINGS_SENTIMENT_PROMPT = """Analyze this earnings call transcript section.

For the overall section, determine:
{{
  "overall_sentiment": "positive" | "neutral" | "negative",
  "key_topics": ["topic1", "topic2", ...],
  "forward_looking_statements": [
    {{"statement": "...", "confidence": "high" | "medium" | "low"}}
  ],
  "hedging_language": ["example of evasive/hedging language if found", ...],
  "notable_quotes": ["significant quote (max 20 words)", ...]
}}

Return ONLY valid JSON.

Transcript section:
{text}"""

ANOMALY_DETECTION_PROMPT = """Compare these financial metrics across years and flag anomalies.

Financial data:
{data}

Flag any of the following:
1. Unusual YoY changes (>20% without clear explanation)
2. Metrics moving in unexpected directions (e.g., revenue up but margins declining)
3. Potential accounting red flags:
   - Revenue growing while operating cash flow declines
   - Increasing days sales outstanding
   - Widening gap between net income and free cash flow
   - Declining asset turnover with growing revenue
4. Trend reversals

Return JSON:
{{
  "anomalies": [
    {{
      "metric": "...",
      "years": "...",
      "description": "...",
      "severity": "high" | "medium" | "low",
      "type": "yoy_change" | "divergence" | "red_flag" | "trend_reversal"
    }}
  ],
  "overall_assessment": "brief 1-2 sentence summary"
}}"""

COMP_ANALYSIS_PROMPT = """Given the following financial data for comparable companies, generate a comparable company analysis.

Comparable company data:
{data}

Provide analysis in JSON format:
{{
  "valuation_comparison": {{
    "summary": "1-2 sentences on relative valuation",
    "most_expensive": {{"ticker": "...", "reason": "..."}},
    "cheapest": {{"ticker": "...", "reason": "..."}}
  }},
  "growth_comparison": {{
    "fastest_growing": "...",
    "slowest_growing": "...",
    "summary": "..."
  }},
  "margin_comparison": {{
    "best_margins": "...",
    "worst_margins": "...",
    "summary": "..."
  }},
  "overall_ranking": [
    {{"ticker": "...", "assessment": "overvalued" | "fairly_valued" | "undervalued", "reason": "..."}}
  ],
  "key_differentiators": [
    {{"ticker": "...", "differentiator": "..."}}
  ]
}}"""
