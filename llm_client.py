"""LLM client with support for OpenAI, Anthropic, and a mock fallback."""

import json
import os
import time
from typing import Dict, Optional

from config import AnalyzerConfig


class LLMClient:
    """Unified LLM client supporting multiple providers.

    Falls back to mock mode (returning sample structured data) when
    no API key is configured, enabling demo/interview presentations
    without live API access.
    """

    def __init__(self, config: AnalyzerConfig = None):
        self.config = config or AnalyzerConfig()
        self.provider = self.config.llm_provider
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_calls = 0
        self._client = None

        if self.provider == "openai":
            api_key = self.config.get_api_key("openai")
            if api_key:
                from openai import OpenAI
                self._client = OpenAI(api_key=api_key)
            else:
                print("  [LLMClient] No OpenAI API key found, falling back to mock mode.")
                self.provider = "mock"

        elif self.provider == "anthropic":
            api_key = self.config.get_api_key("anthropic")
            if api_key:
                import anthropic
                self._client = anthropic.Anthropic(api_key=api_key)
            else:
                print("  [LLMClient] No Anthropic API key found, falling back to mock mode.")
                self.provider = "mock"

    def call(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Make an LLM API call.

        Args:
            system_prompt: System message.
            user_prompt: User message.
            temperature: Sampling temperature (overrides config).
            max_tokens: Max output tokens (overrides config).

        Returns:
            Response text from the LLM.
        """
        temp = temperature if temperature is not None else self.config.temperature_analysis
        max_tok = max_tokens or self.config.max_tokens
        self.total_calls += 1

        if self.provider == "mock":
            return self._mock_response(user_prompt)

        for attempt in range(3):
            try:
                if self.provider == "openai":
                    return self._call_openai(system_prompt, user_prompt, temp, max_tok)
                elif self.provider == "anthropic":
                    return self._call_anthropic(system_prompt, user_prompt, temp, max_tok)
            except Exception as e:
                wait = 2 ** (attempt + 1)
                print(f"  [LLMClient] Attempt {attempt+1} failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)

        print("  [LLMClient] All retries failed, returning empty response.")
        return ""

    def call_with_json_output(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
    ) -> Dict:
        """Make an LLM call and parse the response as JSON.

        Returns:
            Parsed JSON dict, or empty dict on failure.
        """
        raw = self.call(system_prompt, user_prompt, temperature)
        return self._parse_json(raw)

    def _call_openai(
        self, system: str, user: str, temp: float, max_tok: int
    ) -> str:
        response = self._client.chat.completions.create(
            model=self.config.openai_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temp,
            max_tokens=max_tok,
        )
        usage = response.usage
        self.total_input_tokens += usage.prompt_tokens
        self.total_output_tokens += usage.completion_tokens
        return response.choices[0].message.content

    def _call_anthropic(
        self, system: str, user: str, temp: float, max_tok: int
    ) -> str:
        response = self._client.messages.create(
            model=self.config.anthropic_model,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temp,
            max_tokens=max_tok,
        )
        self.total_input_tokens += response.usage.input_tokens
        self.total_output_tokens += response.usage.output_tokens
        return response.content[0].text

    def _parse_json(self, text: str) -> Dict:
        """Extract and parse JSON from LLM response."""
        text = text.strip()
        # Try to find JSON block in markdown code fences
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            text = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            text = text[start:end].strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to find first { or [
            for i, c in enumerate(text):
                if c in "{[":
                    try:
                        return json.loads(text[i:])
                    except json.JSONDecodeError:
                        continue
            return {}

    def _mock_response(self, prompt: str) -> str:
        """Return mock structured data for demo mode."""
        if "extract" in prompt.lower() and "metric" in prompt.lower():
            return json.dumps(_MOCK_FINANCIALS, indent=2)
        elif "risk factor" in prompt.lower():
            return json.dumps(_MOCK_RISK_FACTORS, indent=2)
        elif "md&a" in prompt.lower() or "management discussion" in prompt.lower():
            return json.dumps(_MOCK_MDNA, indent=2)
        elif "earnings" in prompt.lower() and "sentiment" in prompt.lower():
            return json.dumps(_MOCK_EARNINGS_SENTIMENT, indent=2)
        elif "anomal" in prompt.lower():
            return json.dumps(_MOCK_ANOMALIES, indent=2)
        elif "comparable" in prompt.lower() or "comp" in prompt.lower():
            return json.dumps(_MOCK_COMP_ANALYSIS, indent=2)
        return "{}"

    def usage_summary(self) -> Dict:
        """Return token usage summary."""
        # Rough cost estimates
        cost_per_1k_input = 0.005 if self.provider == "openai" else 0.003
        cost_per_1k_output = 0.015 if self.provider == "openai" else 0.015
        est_cost = (
            self.total_input_tokens / 1000 * cost_per_1k_input
            + self.total_output_tokens / 1000 * cost_per_1k_output
        )
        return {
            "provider": self.provider,
            "total_calls": self.total_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "estimated_cost_usd": round(est_cost, 4),
        }


# ---------------------------------------------------------------------------
# Mock data for demo mode
# ---------------------------------------------------------------------------

_MOCK_FINANCIALS = {
    "revenue": {"value": 383285.0, "source_text": "Net sales $383,285 million"},
    "cost_of_revenue": {"value": 214137.0, "source_text": "Cost of sales $214,137"},
    "gross_profit": {"value": 169148.0, "source_text": "Gross margin $169,148"},
    "operating_income": {"value": 114301.0, "source_text": "Operating income $114,301"},
    "net_income": {"value": 96995.0, "source_text": "Net income $96,995 million"},
    "total_assets": {"value": 352583.0, "source_text": "Total assets $352,583"},
    "total_liabilities": {"value": 290437.0, "source_text": "Total liabilities $290,437"},
    "shareholders_equity": {"value": 62146.0, "source_text": "Shareholders equity $62,146"},
    "operating_cash_flow": {"value": 110543.0, "source_text": "Cash from operations $110,543"},
    "capex": {"value": 10959.0, "source_text": "Capital expenditures $10,959"},
    "free_cash_flow": {"value": 99584.0, "source_text": "Free cash flow computed"},
    "eps_basic": {"value": 6.16, "source_text": "Basic EPS $6.16"},
    "eps_diluted": {"value": 6.13, "source_text": "Diluted EPS $6.13"},
}

_MOCK_RISK_FACTORS = [
    {"category": "competitive_risk", "severity": "high",
     "summary": "Intense competition in smartphone and personal computer markets could reduce market share and margins.",
     "is_novel": False},
    {"category": "technology_risk", "severity": "high",
     "summary": "Rapid technological change requires continuous innovation and significant R&D investment.",
     "is_novel": False},
    {"category": "regulatory_risk", "severity": "high",
     "summary": "Ongoing antitrust investigations and regulatory actions in multiple jurisdictions could result in fines or mandated changes.",
     "is_novel": True},
    {"category": "operational_risk", "severity": "medium",
     "summary": "Supply chain concentration in specific geographic regions creates vulnerability to disruption.",
     "is_novel": False},
    {"category": "market_risk", "severity": "medium",
     "summary": "Foreign currency fluctuations impact international revenue and could reduce reported earnings.",
     "is_novel": False},
]

_MOCK_MDNA = {
    "key_business_drivers": [
        "Services revenue growth driven by App Store and subscriptions",
        "iPhone product cycle timing",
        "Expansion of installed base in emerging markets",
    ],
    "management_outlook": {
        "stance": "bullish",
        "evidence": "Management highlighted strong installed base growth and services attach rate acceleration."
    },
    "headwinds": [
        "Foreign currency headwinds estimated at 2-3% impact on revenue",
        "Macroeconomic uncertainty in China",
    ],
    "tailwinds": [
        "AI and ML integration driving upgrade cycles",
        "Growing services ecosystem with high-margin recurring revenue",
    ],
    "capital_allocation": [
        "Continue share buyback program ($90B authorized)",
        "Maintain quarterly dividend growth",
        "Increase R&D spending focused on AI capabilities",
    ],
    "accounting_changes": [],
}

_MOCK_EARNINGS_SENTIMENT = {
    "overall_sentiment": "positive",
    "key_topics": [
        "Revenue beat expectations driven by services",
        "iPhone sales resilient despite macro headwinds",
        "AI features driving engagement and upgrade intent",
    ],
    "forward_looking_statements": [
        {"statement": "We expect services revenue to continue double-digit growth", "confidence": "high"},
        {"statement": "We are optimistic about the upcoming product cycle", "confidence": "medium"},
    ],
    "hedging_language": [
        "We are monitoring the macro environment closely",
    ],
    "notable_quotes": [
        "This was our best quarter for services revenue ever",
    ],
}

_MOCK_ANOMALIES = {
    "anomalies": [
        {
            "metric": "revenue_growth",
            "years": "2022-2023",
            "description": "Revenue declined 2.8% YoY despite continued growth in services, driven by hardware weakness.",
            "severity": "medium",
            "type": "trend_reversal",
        },
        {
            "metric": "shareholders_equity",
            "years": "2021-2023",
            "description": "Shareholders equity declined significantly due to aggressive share buybacks, raising leverage concerns.",
            "severity": "medium",
            "type": "red_flag",
        },
    ],
    "overall_assessment": "Financials are generally strong with growing services offsetting hardware cyclicality. Leverage is elevated but manageable given cash generation.",
}

_MOCK_COMP_ANALYSIS = {
    "valuation_comparison": {
        "summary": "AAPL and MSFT trade at premium multiples justified by quality and cash generation. META trades at a discount due to metaverse spending concerns.",
        "most_expensive": {"ticker": "AAPL", "reason": "Highest P/E driven by brand premium and ecosystem lock-in"},
        "cheapest": {"ticker": "META", "reason": "Lowest P/E due to investor skepticism around Reality Labs spending"},
    },
    "growth_comparison": {
        "fastest_growing": "NVDA",
        "slowest_growing": "AAPL",
        "summary": "NVDA leads with AI-driven demand growth; AAPL shows mature growth profile."
    },
    "margin_comparison": {
        "best_margins": "MSFT",
        "worst_margins": "AMZN",
        "summary": "MSFT leads on operating margin driven by cloud and software mix. AMZN margins compressed by retail operations.",
    },
    "overall_ranking": [
        {"ticker": "META", "assessment": "undervalued", "reason": "Strong cash flow generation trading at discount to peers"},
        {"ticker": "GOOGL", "assessment": "fairly_valued", "reason": "Ad revenue dominance fairly reflected in current multiples"},
        {"ticker": "MSFT", "assessment": "fairly_valued", "reason": "Premium justified by cloud growth and margin expansion"},
        {"ticker": "AAPL", "assessment": "overvalued", "reason": "Premium valuation stretched given low revenue growth"},
        {"ticker": "AMZN", "assessment": "fairly_valued", "reason": "AWS growth offsets retail margin compression"},
    ],
    "key_differentiators": [
        {"ticker": "AAPL", "differentiator": "Unmatched ecosystem lock-in and brand loyalty"},
        {"ticker": "MSFT", "differentiator": "Enterprise software dominance and Azure cloud growth"},
        {"ticker": "GOOGL", "differentiator": "Search and YouTube advertising moat"},
        {"ticker": "AMZN", "differentiator": "E-commerce logistics network and AWS scale"},
        {"ticker": "META", "differentiator": "Social graph ownership and advertising efficiency"},
    ],
}
