"""Configuration for the LLM-powered financial document analyzer."""

import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class AnalyzerConfig:
    """Central configuration for the financial analyzer."""

    # LLM settings
    llm_provider: str = "mock"  # "openai", "anthropic", or "mock"
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-sonnet-4-20250514"
    temperature_extraction: float = 0.1
    temperature_analysis: float = 0.3
    max_tokens: int = 4096

    # SEC settings
    user_agent: str = "Financial Analyzer research@example.com"

    # Target companies for comp analysis
    target_companies: List[str] = field(default_factory=lambda: [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META",
    ])

    # Financial metrics to extract from 10-K filings
    extraction_metrics: List[str] = field(default_factory=lambda: [
        "revenue", "cost_of_revenue", "gross_profit", "operating_income",
        "net_income", "total_assets", "total_liabilities",
        "shareholders_equity", "operating_cash_flow", "capex",
        "free_cash_flow", "eps_basic", "eps_diluted",
    ])

    # Key ratios to calculate
    ratio_metrics: List[str] = field(default_factory=lambda: [
        "gross_margin", "operating_margin", "net_margin",
        "roe", "roa", "debt_to_equity", "current_ratio",
        "fcf_yield", "ev_to_ebitda", "pe_ratio", "revenue_growth_yoy",
    ])

    # Directories
    data_dir: str = "data"
    output_dir: str = "output"
    cache_dir: str = "cache"

    # Chunk size for LLM calls (in tokens)
    max_chunk_tokens: int = 3000

    def get_api_key(self, provider: str = None) -> str:
        """Retrieve API key from environment."""
        provider = provider or self.llm_provider
        if provider == "openai":
            return os.environ.get("OPENAI_API_KEY", "")
        elif provider == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "")
        return ""
