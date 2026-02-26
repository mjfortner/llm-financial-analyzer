"""Visualization utilities for the financial document analyzer."""

import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_financial_trends(
    multi_year_data: pd.DataFrame,
    metrics: List[str] = None,
    title: str = "Financial Metrics Trend",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grouped bar chart of key financial metrics over years.

    Args:
        multi_year_data: DataFrame with metrics as rows, years as columns.
        metrics: Specific metrics to plot (default: revenue, net_income, operating_cf).
        save_path: Path to save figure.
    """
    if metrics is None:
        metrics = ["revenue", "net_income", "operating_cash_flow"]
    metrics = [m for m in metrics if m in multi_year_data.index]

    data = multi_year_data.loc[metrics].T
    fig, ax = plt.subplots(figsize=(12, 6))
    data.plot(kind="bar", ax=ax, width=0.7)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("$ Millions")
    ax.set_xlabel("Fiscal Year")
    ax.legend(title="Metric")
    ax.grid(True, alpha=0.3, axis="y")

    # Format y-axis in thousands/millions
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1000:,.0f}B" if x >= 1000 else f"${x:,.0f}M")
    )

    plt.xticks(rotation=0)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_margin_trends(
    ratios_by_year: Dict[int, Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Line chart of margin trends across years.

    Args:
        ratios_by_year: Dict of year -> ratios dict.
        save_path: Path to save figure.
    """
    margin_keys = ["gross_margin", "operating_margin", "net_margin"]
    years = sorted(ratios_by_year.keys())

    fig, ax = plt.subplots(figsize=(10, 5))
    for key in margin_keys:
        values = [ratios_by_year[y].get(key) for y in years]
        label = key.replace("_", " ").title()
        valid_years = [y for y, v in zip(years, values) if v is not None]
        valid_vals = [v for v in values if v is not None]
        if valid_vals:
            ax.plot(valid_years, valid_vals, "o-", label=label, linewidth=2, markersize=8)

    ax.set_title("Margin Trends", fontsize=14)
    ax.set_ylabel("Margin")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_anomaly_highlights(
    multi_year_data: pd.DataFrame,
    anomalies: List[Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot metrics with red markers on anomalous years.

    Args:
        multi_year_data: Financial data.
        anomalies: List of anomaly dicts from AnomalyDetector.
        save_path: Path to save figure.
    """
    anomaly_metrics = list(set(
        a["metric"] for a in anomalies
        if a["metric"] in multi_year_data.index
    ))

    if not anomaly_metrics:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No metric-level anomalies to plot", ha="center", va="center")
        return fig

    n = len(anomaly_metrics)
    fig, axes = plt.subplots(n, 1, figsize=(12, 4 * n), squeeze=False)

    for i, metric in enumerate(anomaly_metrics):
        ax = axes[i, 0]
        values = multi_year_data.loc[metric].dropna()
        ax.plot(values.index, values.values, "o-", color="steelblue", linewidth=2, markersize=8)

        # Highlight anomalous years
        for a in anomalies:
            if a["metric"] == metric and "-" in a["years"]:
                yr_str = a["years"].split("-")[-1]
                try:
                    yr = int(yr_str)
                    if yr in values.index:
                        ax.plot(yr, values[yr], "o", color="red", markersize=14, zorder=5)
                        ax.annotate(
                            a.get("severity", "").upper(),
                            (yr, values[yr]),
                            textcoords="offset points",
                            xytext=(10, 10),
                            fontsize=9,
                            color="red",
                            fontweight="bold",
                        )
                except ValueError:
                    pass

        ax.set_title(f"{metric}", fontsize=12)
        ax.set_ylabel("$ Millions")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Anomaly Highlights", fontsize=15, y=1.01)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comp_radar(
    comp_table: pd.DataFrame,
    metrics: List[str] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Spider/radar chart for comparing companies on normalized metrics.

    Args:
        comp_table: Comp table from ComparableCompanyAnalysis.
        metrics: Metrics to include in radar.
        save_path: Path to save figure.
    """
    if metrics is None:
        metrics = ["Rev Growth YoY", "Operating Margin", "Net Margin", "ROE", "FCF Margin"]

    companies = comp_table.drop(index=["Mean", "Median"], errors="ignore")
    available = [m for m in metrics if m in companies.columns]
    if not available:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No metrics available for radar chart", ha="center")
        return fig

    # Normalize to 0-1 range
    data = companies[available].copy()
    for col in data.columns:
        col_min = data[col].min()
        col_max = data[col].max()
        if col_max != col_min:
            data[col] = (data[col] - col_min) / (col_max - col_min)
        else:
            data[col] = 0.5

    # Radar chart
    angles = np.linspace(0, 2 * np.pi, len(available), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    colors = plt.cm.Set2(np.linspace(0, 1, len(companies)))
    for i, (ticker, row) in enumerate(data.iterrows()):
        values = row.tolist() + [row.iloc[0]]
        ax.plot(angles, values, "o-", label=ticker, color=colors[i], linewidth=1.5)
        ax.fill(angles, values, alpha=0.1, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(available, fontsize=9)
    ax.set_title("Comparable Company Radar", fontsize=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_football_field(
    football_data: pd.DataFrame,
    target_ticker: str,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Horizontal bar chart showing valuation ranges from different multiples.

    Args:
        football_data: DataFrame from generate_football_field().
        target_ticker: Target company ticker.
        save_path: Path to save figure.
    """
    if football_data.empty:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No data for football field chart", ha="center")
        return fig

    fig, ax = plt.subplots(figsize=(12, 5))

    methods = football_data["Method"].tolist()
    y_pos = range(len(methods))

    for i, (_, row) in enumerate(football_data.iterrows()):
        # Full range bar
        ax.barh(i, row["Max"] - row["Min"], left=row["Min"],
                color="lightgray", edgecolor="gray", height=0.5)
        # IQR bar
        ax.barh(i, row["Q75"] - row["Q25"], left=row["Q25"],
                color="steelblue", alpha=0.7, height=0.5)
        # Median line
        ax.plot([row["Median"], row["Median"]], [i - 0.25, i + 0.25],
                color="darkblue", linewidth=3)

    # Current market cap line
    if "Current" in football_data.columns:
        current = football_data["Current"].iloc[0]
        ax.axvline(current, color="red", linestyle="--", linewidth=2,
                   label=f"Current Mkt Cap (${current/1e6:,.0f}T)")

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(methods)
    ax.set_xlabel("Implied Equity Value ($M)")
    ax.set_title(f"Football Field Valuation: {target_ticker}", fontsize=14)
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"${x/1e6:,.1f}T" if x >= 1e6 else f"${x:,.0f}M")
    )
    ax.legend()
    ax.grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_risk_distribution(
    risk_factors: List[Dict],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Pie chart of risk factors by category.

    Args:
        risk_factors: List of risk factor dicts from FinancialExtractor.
        save_path: Path to save figure.
    """
    if not risk_factors:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No risk factors to plot", ha="center")
        return fig

    categories = {}
    for rf in risk_factors:
        cat = rf.get("category", "other")
        categories[cat] = categories.get(cat, 0) + 1

    fig, ax = plt.subplots(figsize=(8, 8))
    labels = [c.replace("_", " ").title() for c in categories.keys()]
    ax.pie(categories.values(), labels=labels, autopct="%1.0f%%",
           startangle=90, counterclock=False)
    ax.set_title("Risk Factor Distribution by Category", fontsize=14)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def save_all_charts(output_dir: str = "output"):
    """Ensure output directory exists."""
    os.makedirs(output_dir, exist_ok=True)
