"""Comparable company analysis with LLM-powered narrative generation."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from llm_client import LLMClient
from prompts import COMP_ANALYSIS_PROMPT


# Sample financial data for demo mode (FY2023 approximate, in millions USD)
SAMPLE_COMP_DATA = {
    "AAPL": {
        "market_cap": 2_890_000, "revenue": 383_285, "ebitda": 130_541,
        "net_income": 96_995, "total_assets": 352_583, "equity": 62_146,
        "operating_cf": 110_543, "capex": 10_959,
        "revenue_prev": 394_328,
    },
    "MSFT": {
        "market_cap": 2_795_000, "revenue": 211_915, "ebitda": 108_208,
        "net_income": 72_361, "total_assets": 411_976, "equity": 206_223,
        "operating_cf": 87_582, "capex": 28_107,
        "revenue_prev": 198_270,
    },
    "GOOGL": {
        "market_cap": 1_750_000, "revenue": 307_394, "ebitda": 100_675,
        "net_income": 73_795, "total_assets": 402_392, "equity": 283_379,
        "operating_cf": 101_746, "capex": 32_251,
        "revenue_prev": 282_836,
    },
    "AMZN": {
        "market_cap": 1_570_000, "revenue": 574_785, "ebitda": 85_500,
        "net_income": 30_425, "total_assets": 527_854, "equity": 201_875,
        "operating_cf": 84_946, "capex": 48_133,
        "revenue_prev": 513_983,
    },
    "META": {
        "market_cap": 1_220_000, "revenue": 134_902, "ebitda": 58_524,
        "net_income": 39_098, "total_assets": 185_727, "equity": 153_168,
        "operating_cf": 71_113, "capex": 27_266,
        "revenue_prev": 116_609,
    },
}


class ComparableCompanyAnalysis:
    """Performs comparable company analysis across a peer group.

    Calculates valuation multiples, growth rates, margins, and
    generates a football field valuation range.
    """

    def __init__(
        self,
        tickers: List[str],
        financial_data: Optional[Dict[str, Dict]] = None,
    ):
        """Initialize with peer group data.

        Args:
            tickers: List of comparable company tickers.
            financial_data: Dict of ticker -> financial metrics dict.
                           If None, uses built-in sample data for demo.
        """
        self.tickers = tickers
        self.data = financial_data or {
            t: SAMPLE_COMP_DATA[t] for t in tickers if t in SAMPLE_COMP_DATA
        }

    def build_comp_table(self) -> pd.DataFrame:
        """Build comprehensive comparable company table.

        Returns:
            DataFrame with one row per company + mean/median summary rows.
        """
        rows = []
        for ticker in self.tickers:
            d = self.data.get(ticker)
            if not d:
                continue

            market_cap = d.get("market_cap", 0)
            revenue = d.get("revenue", 0)
            ebitda = d.get("ebitda", 0)
            net_income = d.get("net_income", 0)
            assets = d.get("total_assets", 0)
            equity = d.get("equity", 0)
            ocf = d.get("operating_cf", 0)
            capex = d.get("capex", 0)
            rev_prev = d.get("revenue_prev", 0)

            # Enterprise value (simplified: market_cap + debt - cash ~ market_cap * 1.05)
            ev = market_cap * 1.05

            rows.append({
                "Ticker": ticker,
                "Market Cap ($M)": market_cap,
                "Revenue ($M)": revenue,
                "EBITDA ($M)": ebitda,
                "Net Income ($M)": net_income,
                "EV/EBITDA": ev / ebitda if ebitda > 0 else None,
                "P/E": market_cap / net_income if net_income > 0 else None,
                "P/S": market_cap / revenue if revenue > 0 else None,
                "Rev Growth YoY": (revenue - rev_prev) / rev_prev if rev_prev > 0 else None,
                "Gross Margin": d.get("gross_profit", ebitda + revenue * 0.15) / revenue if revenue > 0 else None,
                "Operating Margin": ebitda / revenue if revenue > 0 else None,
                "Net Margin": net_income / revenue if revenue > 0 else None,
                "ROE": net_income / equity if equity > 0 else None,
                "FCF ($M)": ocf - capex,
                "FCF Margin": (ocf - capex) / revenue if revenue > 0 else None,
            })

        df = pd.DataFrame(rows).set_index("Ticker")

        # Add mean and median rows
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        mean_row = df[numeric_cols].mean()
        mean_row.name = "Mean"
        median_row = df[numeric_cols].median()
        median_row.name = "Median"

        df = pd.concat([df, pd.DataFrame([mean_row, median_row])])
        return df

    def calculate_implied_valuation(self, target_ticker: str) -> Dict:
        """Calculate implied equity value using peer median multiples.

        Args:
            target_ticker: Ticker of the company to value.

        Returns:
            Dict with implied values from different multiples.
        """
        comp_table = self.build_comp_table()
        peers = comp_table.drop(index=[target_ticker, "Mean", "Median"], errors="ignore")
        target = self.data.get(target_ticker, {})

        if not target:
            return {}

        revenue = target.get("revenue", 0)
        ebitda = target.get("ebitda", 0)
        net_income = target.get("net_income", 0)
        ocf = target.get("operating_cf", 0)
        capex = target.get("capex", 0)
        fcf = ocf - capex

        result = {}
        multiples = {
            "EV/EBITDA": ("EV/EBITDA", ebitda),
            "P/E": ("P/E", net_income),
            "P/S": ("P/S", revenue),
        }

        for name, (col, base_metric) in multiples.items():
            if col in peers.columns and base_metric > 0:
                peer_multiples = peers[col].dropna()
                if len(peer_multiples) > 0:
                    implied_median = peer_multiples.median() * base_metric
                    implied_mean = peer_multiples.mean() * base_metric
                    result[name] = {
                        "peer_median_multiple": peer_multiples.median(),
                        "peer_mean_multiple": peer_multiples.mean(),
                        "implied_value_median": implied_median,
                        "implied_value_mean": implied_mean,
                        "current_market_cap": target.get("market_cap", 0),
                        "upside_downside": (
                            implied_median / target.get("market_cap", 1) - 1
                        ),
                    }

        return result

    def identify_outliers(self) -> Dict[str, List[str]]:
        """Identify statistical outliers in each metric using IQR method.

        Returns:
            Dict of metric -> list of outlier tickers.
        """
        comp_table = self.build_comp_table()
        companies = comp_table.drop(index=["Mean", "Median"], errors="ignore")
        numeric_cols = companies.select_dtypes(include=[np.number]).columns

        outliers = {}
        for col in numeric_cols:
            vals = companies[col].dropna()
            if len(vals) < 4:
                continue
            q1 = vals.quantile(0.25)
            q3 = vals.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            col_outliers = vals[(vals < lower) | (vals > upper)].index.tolist()
            if col_outliers:
                outliers[col] = col_outliers

        return outliers

    def generate_football_field(self, target_ticker: str) -> pd.DataFrame:
        """Generate football field valuation range data.

        Args:
            target_ticker: Company to value.

        Returns:
            DataFrame with columns: Method, Min, Q25, Median, Q75, Max.
        """
        comp_table = self.build_comp_table()
        peers = comp_table.drop(index=[target_ticker, "Mean", "Median"], errors="ignore")
        target = self.data.get(target_ticker, {})

        if not target:
            return pd.DataFrame()

        rows = []
        configs = [
            ("EV/EBITDA", "EV/EBITDA", target.get("ebitda", 0)),
            ("P/E", "P/E", target.get("net_income", 0)),
            ("P/S", "P/S", target.get("revenue", 0)),
        ]

        for label, col, base in configs:
            if col in peers.columns and base > 0:
                multiples = peers[col].dropna()
                if len(multiples) >= 3:
                    implied = multiples * base
                    rows.append({
                        "Method": label,
                        "Min": implied.min(),
                        "Q25": implied.quantile(0.25),
                        "Median": implied.median(),
                        "Q75": implied.quantile(0.75),
                        "Max": implied.max(),
                        "Current": target.get("market_cap", 0),
                    })

        return pd.DataFrame(rows)

    def llm_comp_narrative(self, llm: LLMClient) -> Dict:
        """Generate qualitative comp analysis using LLM.

        Args:
            llm: LLMClient instance.

        Returns:
            LLM analysis dict.
        """
        comp_table = self.build_comp_table()
        prompt = COMP_ANALYSIS_PROMPT.format(data=comp_table.to_string())

        return llm.call_with_json_output(
            system_prompt="You are a senior investment banking analyst performing comparable company analysis.",
            user_prompt=prompt,
            temperature=0.3,
        )
