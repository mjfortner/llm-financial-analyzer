"""Financial data extraction and ratio calculation from SEC filings."""

from typing import Dict, List, Optional

import pandas as pd

from config import AnalyzerConfig
from document_parser import DocumentParser
from llm_client import LLMClient
from prompts import (
    ANALYZE_MDNA_PROMPT,
    ANALYZE_RISK_FACTORS_PROMPT,
    EXTRACT_FINANCIALS_PROMPT,
)


class FinancialExtractor:
    """Extracts structured financial data from 10-K filings using LLMs.

    Combines LLM-based extraction with deterministic ratio calculations
    and validation checks.
    """

    def __init__(self, llm: LLMClient, parser: DocumentParser, config: AnalyzerConfig = None):
        self.llm = llm
        self.parser = parser
        self.config = config or AnalyzerConfig()

    def extract_from_10k(self, parsed_10k: Dict[str, str]) -> Dict:
        """Extract financial metrics from a parsed 10-K filing.

        Args:
            parsed_10k: Dict of section_name -> text from DocumentParser.

        Returns:
            Dict of metric_name -> {"value": float, "source_text": str}.
        """
        # Use financial statements section, or fall back to full text
        fin_text = parsed_10k.get(
            "financial_statements",
            parsed_10k.get("full_text", ""),
        )

        # Chunk if too long
        chunks = self.parser.chunk_text(fin_text, self.config.max_chunk_tokens)

        all_metrics = {}
        for chunk in chunks:
            prompt = EXTRACT_FINANCIALS_PROMPT.format(
                metrics_list=", ".join(self.config.extraction_metrics),
                text=chunk,
            )
            result = self.llm.call_with_json_output(
                system_prompt="You are a financial data extraction specialist. Extract exact figures from SEC filings.",
                user_prompt=prompt,
                temperature=self.config.temperature_extraction,
            )

            for metric, data in result.items():
                if metric in self.config.extraction_metrics:
                    if isinstance(data, dict) and data.get("value") is not None:
                        # Keep first non-null extraction
                        if metric not in all_metrics or all_metrics[metric]["value"] is None:
                            all_metrics[metric] = data

        # Validate
        all_metrics = self._validate(all_metrics)
        return all_metrics

    def _validate(self, metrics: Dict) -> Dict:
        """Run sanity checks on extracted metrics."""
        def val(key):
            return metrics.get(key, {}).get("value")

        # Revenue should be positive
        if val("revenue") is not None and val("revenue") <= 0:
            metrics["revenue"]["_warning"] = "Revenue is non-positive"

        # Assets = Liabilities + Equity (within 5%)
        assets = val("total_assets")
        liab = val("total_liabilities")
        equity = val("shareholders_equity")
        if all(v is not None for v in [assets, liab, equity]):
            expected = liab + equity
            if assets > 0:
                diff_pct = abs(assets - expected) / assets
                if diff_pct > 0.05:
                    metrics.setdefault("_validation", []).append(
                        f"Balance sheet check: assets={assets:.0f}, "
                        f"liab+equity={expected:.0f}, diff={diff_pct:.1%}"
                    )

        # FCF should be close to OCF - CapEx
        ocf = val("operating_cash_flow")
        capex = val("capex")
        fcf = val("free_cash_flow")
        if all(v is not None for v in [ocf, capex, fcf]):
            expected_fcf = ocf - abs(capex)
            if fcf > 0:
                diff_pct = abs(fcf - expected_fcf) / fcf
                if diff_pct > 0.10:
                    metrics.setdefault("_validation", []).append(
                        f"FCF check: reported={fcf:.0f}, OCF-CapEx={expected_fcf:.0f}"
                    )

        return metrics

    def calculate_ratios(self, financials: Dict) -> Dict[str, Optional[float]]:
        """Calculate financial ratios from extracted data.

        Args:
            financials: Dict from extract_from_10k().

        Returns:
            Dict of ratio_name -> value (or None if inputs missing).
        """
        def val(key):
            v = financials.get(key, {}).get("value")
            return float(v) if v is not None else None

        revenue = val("revenue")
        cogs = val("cost_of_revenue")
        gross = val("gross_profit")
        op_income = val("operating_income")
        net_income = val("net_income")
        assets = val("total_assets")
        liabilities = val("total_liabilities")
        equity = val("shareholders_equity")
        ocf = val("operating_cash_flow")
        capex = val("capex")
        fcf = val("free_cash_flow")

        ratios = {}

        # Margins
        ratios["gross_margin"] = gross / revenue if revenue and gross else None
        ratios["operating_margin"] = op_income / revenue if revenue and op_income else None
        ratios["net_margin"] = net_income / revenue if revenue and net_income else None

        # Returns
        ratios["roe"] = net_income / equity if equity and net_income else None
        ratios["roa"] = net_income / assets if assets and net_income else None

        # Leverage
        ratios["debt_to_equity"] = liabilities / equity if equity and liabilities else None

        # Cash flow
        if revenue and fcf:
            ratios["fcf_yield"] = fcf / revenue
        elif revenue and ocf and capex:
            ratios["fcf_yield"] = (ocf - abs(capex)) / revenue
        else:
            ratios["fcf_yield"] = None

        # Placeholders for market-dependent ratios
        ratios["ev_to_ebitda"] = None
        ratios["pe_ratio"] = None
        ratios["current_ratio"] = None
        ratios["revenue_growth_yoy"] = None

        return ratios

    def extract_multi_year(
        self, parsed_10ks: Dict[int, Dict[str, str]]
    ) -> pd.DataFrame:
        """Extract financials for multiple years.

        Args:
            parsed_10ks: Dict of year -> parsed 10-K sections.

        Returns:
            DataFrame with metrics as rows and years as columns.
        """
        results = {}
        for year, sections in parsed_10ks.items():
            print(f"  Extracting {year}...")
            financials = self.extract_from_10k(sections)
            row = {k: v.get("value") for k, v in financials.items() if isinstance(v, dict)}
            results[year] = row

        df = pd.DataFrame(results)
        df.columns.name = "Year"
        return df

    def analyze_risk_factors(self, parsed_10k: Dict[str, str]) -> List[Dict]:
        """Analyze risk factors section using LLM.

        Returns:
            List of risk factor dicts.
        """
        risk_text = parsed_10k.get("risk_factors", "")
        if not risk_text:
            return []

        chunks = self.parser.chunk_text(risk_text, self.config.max_chunk_tokens)
        prompt = ANALYZE_RISK_FACTORS_PROMPT.format(text=chunks[0])

        result = self.llm.call_with_json_output(
            system_prompt="You are a financial risk analyst reviewing SEC filings.",
            user_prompt=prompt,
            temperature=self.config.temperature_analysis,
        )

        if isinstance(result, list):
            return result
        return result.get("risks", [])

    def analyze_mdna(self, parsed_10k: Dict[str, str]) -> Dict:
        """Analyze MD&A section using LLM.

        Returns:
            Dict with business drivers, outlook, headwinds, tailwinds.
        """
        mdna_text = parsed_10k.get("mdna", "")
        if not mdna_text:
            return {}

        chunks = self.parser.chunk_text(mdna_text, self.config.max_chunk_tokens)
        prompt = ANALYZE_MDNA_PROMPT.format(text=chunks[0])

        return self.llm.call_with_json_output(
            system_prompt="You are a senior equity research analyst reviewing corporate filings.",
            user_prompt=prompt,
            temperature=self.config.temperature_analysis,
        )
