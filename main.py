#!/usr/bin/env python3
"""LLM-Powered Financial Document Analyzer — Main entry point.

Ingests 10-K filings and earnings transcripts, extracts structured
financial data, detects anomalies, and performs comparable company analysis.

Supports a full demo mode using mock data (no API keys or SEC downloads
required), making it presentation-ready for interviews.

Usage:
    python main.py --demo                     # run demo with mock data
    python main.py --ticker AAPL --years 3    # analyze Apple, last 3 years
    python main.py --ticker MSFT --mode comp --peers AAPL,GOOGL,AMZN,META
    python main.py --llm-provider openai      # use OpenAI GPT-4o
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from anomaly_detector import AnomalyDetector
from comp_analysis import ComparableCompanyAnalysis, SAMPLE_COMP_DATA
from config import AnalyzerConfig
from document_parser import DocumentParser
from financial_extractor import FinancialExtractor
from llm_client import LLMClient
from sec_fetcher import SECFetcher
from visualization import (
    plot_anomaly_highlights,
    plot_comp_radar,
    plot_financial_trends,
    plot_football_field,
    plot_margin_trends,
    plot_risk_distribution,
    save_all_charts,
)

console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM-Powered Financial Document Analyzer"
    )
    parser.add_argument("--ticker", default="AAPL", help="Target company ticker.")
    parser.add_argument(
        "--peers", default="MSFT,GOOGL,AMZN,META",
        help="Comma-separated peer tickers for comp analysis.",
    )
    parser.add_argument("--years", type=int, default=3, help="Number of years to analyze.")
    parser.add_argument(
        "--mode", choices=["full", "extract", "risk", "comp", "demo"], default="demo",
        help="Analysis mode (default: demo).",
    )
    parser.add_argument(
        "--llm-provider", choices=["openai", "anthropic", "mock"], default="mock",
        help="LLM provider (default: mock for demo).",
    )
    parser.add_argument("--output-dir", default="output", help="Output directory.")
    parser.add_argument("--no-plots", action="store_true", help="Skip charts.")
    return parser.parse_args()


def run_demo(config: AnalyzerConfig, output_dir: str, generate_plots: bool):
    """Run full demo with mock data — no API keys or downloads needed."""
    console.print(Panel(
        "[bold]LLM Financial Document Analyzer — Demo Mode[/bold]\n"
        "Using mock data for AAPL with sample financial metrics.\n"
        "In production, this connects to SEC EDGAR and OpenAI/Anthropic APIs.",
        title="Financial Analyzer",
        border_style="blue",
    ))

    llm = LLMClient(config)
    parser = DocumentParser()
    extractor = FinancialExtractor(llm, parser, config)

    # --- Step 1: Financial Extraction ---
    console.print("\n[bold cyan]1. FINANCIAL DATA EXTRACTION[/bold cyan]")
    console.print("   Simulating 10-K filing extraction for AAPL...")

    # Use mock LLM response
    mock_10k = {"financial_statements": "Mock 10-K financial statements text", "full_text": "Mock"}
    financials = extractor.extract_from_10k(mock_10k)

    table = Table(title="Extracted Financial Metrics (AAPL FY2023)", show_lines=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value ($M)", justify="right", style="green")
    table.add_column("Source", style="dim")

    for metric, data in financials.items():
        if isinstance(data, dict) and "value" in data:
            val = data["value"]
            source = data.get("source_text", "")[:40]
            if metric in ("eps_basic", "eps_diluted"):
                table.add_row(metric, f"${val:,.2f}", source)
            else:
                table.add_row(metric, f"${val:,.0f}", source)
    console.print(table)

    # --- Step 2: Ratio Calculation ---
    console.print("\n[bold cyan]2. FINANCIAL RATIO ANALYSIS[/bold cyan]")
    ratios = extractor.calculate_ratios(financials)

    ratio_table = Table(title="Calculated Ratios", show_lines=True)
    ratio_table.add_column("Ratio", style="cyan")
    ratio_table.add_column("Value", justify="right", style="green")

    for name, value in ratios.items():
        if value is not None:
            if "margin" in name or "roe" in name or "roa" in name or "yield" in name:
                ratio_table.add_row(name, f"{value:.1%}")
            elif "debt" in name or "current" in name:
                ratio_table.add_row(name, f"{value:.2f}x")
            else:
                ratio_table.add_row(name, f"{value:.2f}")
    console.print(ratio_table)

    # --- Step 3: Risk Factor Analysis ---
    console.print("\n[bold cyan]3. RISK FACTOR ANALYSIS[/bold cyan]")
    risk_factors = extractor.analyze_risk_factors({"risk_factors": "Mock risk factors text"})

    if risk_factors:
        risk_table = Table(title="Key Risk Factors", show_lines=True)
        risk_table.add_column("Category", style="cyan")
        risk_table.add_column("Severity", style="yellow")
        risk_table.add_column("Summary")
        risk_table.add_column("Novel?", justify="center")

        for rf in risk_factors:
            severity_color = {"high": "red", "medium": "yellow", "low": "green"}.get(rf.get("severity", ""), "white")
            risk_table.add_row(
                rf.get("category", ""),
                f"[{severity_color}]{rf.get('severity', '').upper()}[/{severity_color}]",
                rf.get("summary", ""),
                "Yes" if rf.get("is_novel") else "No",
            )
        console.print(risk_table)

    # --- Step 4: MD&A Analysis ---
    console.print("\n[bold cyan]4. MD&A ANALYSIS[/bold cyan]")
    mdna = extractor.analyze_mdna({"mdna": "Mock MD&A text"})

    if mdna:
        console.print(f"  Management Outlook: [bold]{mdna.get('management_outlook', {}).get('stance', 'N/A').upper()}[/bold]")
        console.print(f"  Evidence: {mdna.get('management_outlook', {}).get('evidence', 'N/A')}")
        console.print("\n  Key Business Drivers:")
        for driver in mdna.get("key_business_drivers", []):
            console.print(f"    - {driver}")
        console.print("\n  Headwinds:")
        for h in mdna.get("headwinds", []):
            console.print(f"    - [red]{h}[/red]")
        console.print("\n  Tailwinds:")
        for t in mdna.get("tailwinds", []):
            console.print(f"    - [green]{t}[/green]")

    # --- Step 5: Anomaly Detection ---
    console.print("\n[bold cyan]5. ANOMALY DETECTION[/bold cyan]")

    # Build multi-year mock data
    multi_year = pd.DataFrame({
        2021: {"revenue": 365_817, "net_income": 94_680, "operating_cash_flow": 104_038, "total_assets": 351_002, "shareholders_equity": 63_090},
        2022: {"revenue": 394_328, "net_income": 99_803, "operating_cash_flow": 122_151, "total_assets": 352_755, "shareholders_equity": 50_672},
        2023: {"revenue": 383_285, "net_income": 96_995, "operating_cash_flow": 110_543, "total_assets": 352_583, "shareholders_equity": 62_146},
    })

    detector = AnomalyDetector(multi_year)
    detector.detect_yoy_anomalies()
    detector.detect_ratio_divergence()
    detector.detect_accounting_red_flags()

    # Also get LLM analysis
    llm_anomalies = detector.llm_anomaly_analysis(llm)
    report = detector.generate_report()

    console.print(f"  Total anomalies detected: {report['total_anomalies']}")
    console.print(f"  High severity: {report['severity_counts']['high']}")
    console.print(f"  Medium severity: {report['severity_counts']['medium']}")

    if report["anomalies"]:
        anomaly_table = Table(title="Detected Anomalies", show_lines=True)
        anomaly_table.add_column("Metric", style="cyan")
        anomaly_table.add_column("Period", style="dim")
        anomaly_table.add_column("Type")
        anomaly_table.add_column("Severity")
        anomaly_table.add_column("Description")

        for a in report["anomalies"]:
            sev = a.get("severity", "low")
            color = {"high": "red", "medium": "yellow", "low": "green"}.get(sev, "white")
            anomaly_table.add_row(
                a.get("metric", ""),
                a.get("years", ""),
                a.get("type", ""),
                f"[{color}]{sev.upper()}[/{color}]",
                a.get("description", ""),
            )
        console.print(anomaly_table)

    if llm_anomalies:
        console.print(f"\n  LLM Assessment: {llm_anomalies.get('overall_assessment', 'N/A')}")

    # --- Step 6: Comparable Company Analysis ---
    console.print("\n[bold cyan]6. COMPARABLE COMPANY ANALYSIS[/bold cyan]")
    peers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]
    comp = ComparableCompanyAnalysis(peers)
    comp_table_df = comp.build_comp_table()

    # Display comp table
    display_table = Table(title="Comparable Company Table", show_lines=True)
    display_table.add_column("Ticker", style="cyan")
    for col in ["Market Cap ($M)", "Revenue ($M)", "EV/EBITDA", "P/E", "P/S",
                 "Rev Growth YoY", "Operating Margin", "Net Margin", "ROE"]:
        if col in comp_table_df.columns:
            display_table.add_column(col, justify="right")

    for ticker, row in comp_table_df.iterrows():
        values = [str(ticker)]
        for col in ["Market Cap ($M)", "Revenue ($M)", "EV/EBITDA", "P/E", "P/S",
                     "Rev Growth YoY", "Operating Margin", "Net Margin", "ROE"]:
            if col in comp_table_df.columns:
                v = row[col]
                if pd.isna(v):
                    values.append("N/A")
                elif "Margin" in col or "Growth" in col or col == "ROE":
                    values.append(f"{v:.1%}")
                elif col in ("EV/EBITDA", "P/E", "P/S"):
                    values.append(f"{v:.1f}x")
                else:
                    values.append(f"${v:,.0f}")
        display_table.add_row(*values)
    console.print(display_table)

    # Implied valuation
    console.print("\n  [bold]Implied Valuation for AAPL:[/bold]")
    implied = comp.calculate_implied_valuation("AAPL")
    for method, vals in implied.items():
        upside = vals["upside_downside"]
        color = "green" if upside > 0 else "red"
        console.print(
            f"    {method:<12s} Implied: ${vals['implied_value_median']:>12,.0f}M  "
            f"Current: ${vals['current_market_cap']:>12,.0f}M  "
            f"[{color}]{upside:+.1%}[/{color}]"
        )

    # LLM comp narrative
    console.print("\n  [bold]LLM Comparable Analysis:[/bold]")
    narrative = comp.llm_comp_narrative(llm)
    if narrative:
        val_summary = narrative.get("valuation_comparison", {}).get("summary", "")
        if val_summary:
            console.print(f"    Valuation: {val_summary}")
        growth_summary = narrative.get("growth_comparison", {}).get("summary", "")
        if growth_summary:
            console.print(f"    Growth: {growth_summary}")

        console.print("\n    Rankings:")
        for r in narrative.get("overall_ranking", []):
            assessment = r.get("assessment", "")
            color = {"undervalued": "green", "overvalued": "red"}.get(assessment, "yellow")
            console.print(f"      {r['ticker']}: [{color}]{assessment}[/{color}] — {r.get('reason', '')}")

    # --- Step 7: Visualizations ---
    if generate_plots:
        console.print("\n[bold cyan]7. GENERATING VISUALIZATIONS[/bold cyan]")
        save_all_charts(output_dir)

        plot_financial_trends(multi_year, save_path=os.path.join(output_dir, "financial_trends.png"))
        plt.close()

        ratios_by_year = {}
        for year in multi_year.columns:
            yr_fin = {k: {"value": v} for k, v in multi_year[year].items()}
            extractor_temp = FinancialExtractor(llm, parser, config)
            ratios_by_year[year] = extractor_temp.calculate_ratios(yr_fin)
        plot_margin_trends(ratios_by_year, save_path=os.path.join(output_dir, "margin_trends.png"))
        plt.close()

        plot_anomaly_highlights(multi_year, report["anomalies"],
                                 save_path=os.path.join(output_dir, "anomaly_highlights.png"))
        plt.close()

        plot_comp_radar(comp_table_df, save_path=os.path.join(output_dir, "comp_radar.png"))
        plt.close()

        football = comp.generate_football_field("AAPL")
        plot_football_field(football, "AAPL", save_path=os.path.join(output_dir, "football_field.png"))
        plt.close()

        if risk_factors:
            plot_risk_distribution(risk_factors, save_path=os.path.join(output_dir, "risk_distribution.png"))
            plt.close()

        console.print(f"    Charts saved to {output_dir}/")

    # --- Usage Summary ---
    console.print("\n[bold cyan]LLM USAGE SUMMARY[/bold cyan]")
    usage = llm.usage_summary()
    console.print(f"  Provider: {usage['provider']}")
    console.print(f"  Total API calls: {usage['total_calls']}")
    console.print(f"  Input tokens: {usage['input_tokens']:,}")
    console.print(f"  Output tokens: {usage['output_tokens']:,}")
    console.print(f"  Estimated cost: ${usage['estimated_cost_usd']:.4f}")

    console.print(Panel(
        "[bold green]Analysis complete![/bold green]\n"
        "Run with --llm-provider openai or --llm-provider anthropic for live LLM analysis.",
        border_style="green",
    ))


def run_live(args, config: AnalyzerConfig, output_dir: str, generate_plots: bool):
    """Run live analysis fetching real SEC filings and using LLM APIs."""
    console.print(Panel(
        f"[bold]Analyzing {args.ticker}[/bold]\n"
        f"Provider: {args.llm_provider} | Years: {args.years} | Mode: {args.mode}",
        title="Financial Analyzer",
        border_style="blue",
    ))

    llm = LLMClient(config)
    parser = DocumentParser()
    extractor = FinancialExtractor(llm, parser, config)
    fetcher = SECFetcher(config)

    if args.mode in ("full", "extract"):
        console.print("\n[bold cyan]Fetching SEC Filings...[/bold cyan]")
        current_year = 2024
        parsed_10ks = {}
        for y in range(current_year - args.years + 1, current_year + 1):
            raw = fetcher.fetch_10k(args.ticker, y)
            if raw:
                parsed_10ks[y] = parser.parse_10k(raw)
                console.print(f"  Parsed {args.ticker} 10-K for {y} ({len(raw):,} chars)")
            else:
                console.print(f"  [yellow]Could not fetch {args.ticker} 10-K for {y}[/yellow]")

        if parsed_10ks:
            multi_year = extractor.extract_multi_year(parsed_10ks)
            console.print(multi_year.to_string())

    if args.mode in ("full", "comp"):
        peers = [args.ticker] + [p.strip() for p in args.peers.split(",") if p.strip()]
        comp = ComparableCompanyAnalysis(peers)
        comp_table_df = comp.build_comp_table()
        console.print(comp_table_df.to_string(float_format=lambda x: f"{x:.2f}"))

        narrative = comp.llm_comp_narrative(llm)
        console.print(json.dumps(narrative, indent=2))

    usage = llm.usage_summary()
    console.print(f"\n  LLM Usage: {usage['total_calls']} calls, "
                  f"est. cost ${usage['estimated_cost_usd']:.4f}")


def main():
    args = parse_args()
    config = AnalyzerConfig(llm_provider=args.llm_provider)
    output_dir = args.output_dir
    generate_plots = not args.no_plots

    if args.mode == "demo" or args.llm_provider == "mock":
        run_demo(config, output_dir, generate_plots)
    else:
        run_live(args, config, output_dir, generate_plots)


if __name__ == "__main__":
    main()
