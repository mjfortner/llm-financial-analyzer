"""Financial anomaly detection across multi-year data."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from llm_client import LLMClient
from prompts import ANOMALY_DETECTION_PROMPT


class AnomalyDetector:
    """Detects anomalies and red flags in multi-year financial data.

    Combines rule-based checks (YoY changes, ratio divergences,
    accounting red flags) with optional LLM-powered pattern detection.
    """

    YOY_THRESHOLD = 0.20  # 20% change flagged

    def __init__(self, multi_year_data: pd.DataFrame):
        """Initialize with multi-year financial data.

        Args:
            multi_year_data: DataFrame with metrics as rows, years as columns.
        """
        self.data = multi_year_data
        self.anomalies: List[Dict] = []

    def detect_yoy_anomalies(self) -> List[Dict]:
        """Flag metrics with >20% year-over-year change."""
        results = []
        years = sorted(self.data.columns)

        for i in range(1, len(years)):
            prev_year = years[i - 1]
            curr_year = years[i]

            for metric in self.data.index:
                prev_val = self.data.loc[metric, prev_year]
                curr_val = self.data.loc[metric, curr_year]

                if pd.isna(prev_val) or pd.isna(curr_val) or prev_val == 0:
                    continue

                pct_change = (curr_val - prev_val) / abs(prev_val)
                if abs(pct_change) > self.YOY_THRESHOLD:
                    severity = "high" if abs(pct_change) > 0.40 else "medium"
                    results.append({
                        "metric": metric,
                        "years": f"{prev_year}-{curr_year}",
                        "change_pct": pct_change,
                        "description": (
                            f"{metric} changed {pct_change:+.1%} "
                            f"from {prev_val:,.0f} to {curr_val:,.0f}"
                        ),
                        "severity": severity,
                        "type": "yoy_change",
                    })

        self.anomalies.extend(results)
        return results

    def detect_ratio_divergence(self) -> List[Dict]:
        """Flag when margins or ratios move in unusual directions."""
        results = []
        years = sorted(self.data.columns)

        margin_metrics = [
            m for m in self.data.index
            if "margin" in m.lower() or "roe" in m.lower() or "roa" in m.lower()
        ]

        for metric in margin_metrics:
            values = self.data.loc[metric, years].dropna()
            if len(values) < 3:
                continue

            # Check for trend reversal: monotonically increasing then decreasing
            diffs = values.diff().dropna()
            sign_changes = (diffs.iloc[:-1].values * diffs.iloc[1:].values < 0).sum()

            if sign_changes >= 2:
                results.append({
                    "metric": metric,
                    "years": f"{years[0]}-{years[-1]}",
                    "description": f"{metric} shows volatile trend with {sign_changes} direction changes",
                    "severity": "medium",
                    "type": "divergence",
                })

        self.anomalies.extend(results)
        return results

    def detect_accounting_red_flags(self) -> List[Dict]:
        """Detect potential accounting red flags."""
        results = []
        years = sorted(self.data.columns)

        if len(years) < 2:
            return results

        def get_growth(metric: str) -> Optional[float]:
            vals = self.data.loc[metric, years].dropna() if metric in self.data.index else pd.Series()
            if len(vals) >= 2:
                first, last = vals.iloc[0], vals.iloc[-1]
                if first != 0:
                    return (last - first) / abs(first)
            return None

        # Revenue growing but cash flow declining
        rev_growth = get_growth("revenue")
        ocf_growth = get_growth("operating_cash_flow")
        if rev_growth is not None and ocf_growth is not None:
            if rev_growth > 0.05 and ocf_growth < -0.05:
                results.append({
                    "metric": "revenue vs operating_cash_flow",
                    "years": f"{years[0]}-{years[-1]}",
                    "description": (
                        f"Revenue grew {rev_growth:.1%} but operating cash flow "
                        f"declined {ocf_growth:.1%} — potential earnings quality concern"
                    ),
                    "severity": "high",
                    "type": "red_flag",
                })

        # Net income growing faster than cash flow
        ni_growth = get_growth("net_income")
        if ni_growth is not None and ocf_growth is not None:
            if ni_growth > 0.10 and (ni_growth - ocf_growth) > 0.20:
                results.append({
                    "metric": "net_income vs operating_cash_flow",
                    "years": f"{years[0]}-{years[-1]}",
                    "description": (
                        f"Net income grew {ni_growth:.1%} vs cash flow {ocf_growth:.1%} "
                        f"— widening gap may indicate aggressive accounting"
                    ),
                    "severity": "high",
                    "type": "red_flag",
                })

        # Declining asset turnover with growing revenue
        if "total_assets" in self.data.index and "revenue" in self.data.index:
            asset_growth = get_growth("total_assets")
            if rev_growth is not None and asset_growth is not None:
                if asset_growth > rev_growth * 1.5 and asset_growth > 0.10:
                    results.append({
                        "metric": "asset_turnover",
                        "years": f"{years[0]}-{years[-1]}",
                        "description": (
                            f"Assets grew {asset_growth:.1%} vs revenue {rev_growth:.1%} "
                            f"— declining asset utilization efficiency"
                        ),
                        "severity": "medium",
                        "type": "red_flag",
                    })

        self.anomalies.extend(results)
        return results

    def llm_anomaly_analysis(self, llm: LLMClient) -> Dict:
        """Use LLM for deeper anomaly pattern detection.

        Args:
            llm: LLMClient instance.

        Returns:
            LLM analysis dict.
        """
        data_str = self.data.to_string()
        prompt = ANOMALY_DETECTION_PROMPT.format(data=data_str)

        return llm.call_with_json_output(
            system_prompt="You are a forensic accountant and financial analyst reviewing multi-year financial data.",
            user_prompt=prompt,
            temperature=0.2,
        )

    def generate_report(self) -> Dict:
        """Generate a summary report of all detected anomalies.

        Returns:
            Dict with categorized anomalies and severity counts.
        """
        if not self.anomalies:
            self.detect_yoy_anomalies()
            self.detect_ratio_divergence()
            self.detect_accounting_red_flags()

        severity_counts = {"high": 0, "medium": 0, "low": 0}
        for a in self.anomalies:
            severity_counts[a.get("severity", "low")] += 1

        return {
            "total_anomalies": len(self.anomalies),
            "severity_counts": severity_counts,
            "anomalies": self.anomalies,
            "high_severity": [a for a in self.anomalies if a.get("severity") == "high"],
        }
