# LLM-Powered Financial Document Analyzer

An AI-powered system that ingests SEC 10-K filings and earnings transcripts, extracts structured financial data, detects anomalies, analyzes risk factors, and performs comparable company analysis — with a full demo mode that works without API keys.

## Features

- **10-K financial extraction** — LLM-powered extraction of 13 key metrics with source citations
- **Ratio calculation** — gross/operating/net margins, ROE, ROA, debt-to-equity, FCF yield
- **Risk factor analysis** — categorizes risks (market, operational, regulatory, financial, competitive, technology) with severity levels
- **MD&A analysis** — extracts management outlook, business drivers, headwinds, tailwinds
- **Anomaly detection** — rule-based (YoY changes, ratio divergences, accounting red flags) + LLM-powered pattern detection
- **Comparable company analysis** — comp table, implied valuation, football field chart, peer ranking
- **Multi-provider LLM support** — OpenAI (GPT-4o), Anthropic (Claude), or mock mode
- **Demo mode** — fully functional with realistic mock data, no API keys needed
- **Rich terminal output** — formatted tables, colored text, panels for interview presentations

## Project Structure

```
llm-financial-analyzer/
├── config.py              # LLM settings, target companies, metrics to extract
├── sec_fetcher.py         # SEC EDGAR 10-K downloader with rate limiting
├── document_parser.py     # 10-K section extraction + earnings transcript parsing
├── llm_client.py          # Unified OpenAI/Anthropic/mock client with retries
├── prompts.py             # 6 specialized prompt templates for financial analysis
├── financial_extractor.py # LLM extraction + validation + ratio calculation
├── anomaly_detector.py    # Rule-based + LLM anomaly detection across years
├── comp_analysis.py       # Comp table, implied valuation, football field
├── visualization.py       # 6 chart types (trends, radar, football field, etc.)
├── main.py                # CLI entry point with demo and live analysis modes
└── requirements.txt       # Python dependencies
```

## File Descriptions

| File | Description |
|---|---|
| **config.py** | `AnalyzerConfig` dataclass: LLM provider selection (openai/anthropic/mock), model names, temperature settings (0.1 for extraction, 0.3 for analysis), target companies (AAPL, MSFT, GOOGL, AMZN, META), 13 metrics to extract, 11 ratios to calculate, directory paths. `get_api_key()` reads from environment variables. |
| **sec_fetcher.py** | `SECFetcher` class: `fetch_10k()` downloads 10-K filings from EDGAR full-text search API, caches locally. `fetch_earnings_transcript()` loads from local files. Enforces SEC rate limit (0.12s between requests, under the 10 req/s limit). `_extract_text()` cleans HTML with BeautifulSoup. |
| **document_parser.py** | `DocumentParser` class: `parse_10k()` uses regex to locate Item 1 (Business), Item 1A (Risk Factors), Item 7 (MD&A), Item 8 (Financial Statements). `parse_earnings_transcript()` splits into prepared remarks and Q&A, extracts speaker names/titles. `chunk_text()` splits long text into LLM-sized chunks with overlap using tiktoken for accurate token counting. |
| **llm_client.py** | `LLMClient` class: unified interface for OpenAI, Anthropic, and mock providers. `call()` makes API calls with retry logic (3 attempts, exponential backoff). `call_with_json_output()` parses JSON from responses (handles markdown code fences). `_mock_response()` returns realistic sample data for 6 analysis types. Tracks input/output token counts and estimates API cost. Falls back to mock if no API key found. |
| **prompts.py** | Six prompt templates: `EXTRACT_FINANCIALS_PROMPT` (metric extraction with source text), `ANALYZE_RISK_FACTORS_PROMPT` (6 risk categories + severity + novelty), `ANALYZE_MDNA_PROMPT` (outlook, drivers, headwinds, tailwinds), `EARNINGS_SENTIMENT_PROMPT` (sentiment, topics, forward-looking statements, hedging language), `ANOMALY_DETECTION_PROMPT` (YoY changes, divergences, red flags), `COMP_ANALYSIS_PROMPT` (valuation, growth, margin comparison + rankings). |
| **financial_extractor.py** | `FinancialExtractor` class: `extract_from_10k()` chunks financial statements and calls LLM to extract 13 metrics. `_validate()` runs sanity checks (revenue > 0, assets ≈ liabilities + equity, FCF ≈ OCF − CapEx). `calculate_ratios()` computes 7 ratios from extracted data. `extract_multi_year()` processes multiple years into a DataFrame. `analyze_risk_factors()` and `analyze_mdna()` use LLM prompts for qualitative analysis. |
| **anomaly_detector.py** | `AnomalyDetector` class: `detect_yoy_anomalies()` flags >20% YoY changes. `detect_ratio_divergence()` identifies volatile trends. `detect_accounting_red_flags()` catches revenue/cash flow divergence, net income vs cash flow gaps, declining asset turnover. `llm_anomaly_analysis()` sends structured data to LLM for deeper pattern detection. `generate_report()` aggregates all anomalies with severity counts. |
| **comp_analysis.py** | `ComparableCompanyAnalysis` class with built-in FY2023 sample data for FAANG. `build_comp_table()` creates 15-column table with mean/median rows. `calculate_implied_valuation()` applies peer multiples (EV/EBITDA, P/E, P/S) to compute implied value vs current market cap. `identify_outliers()` uses IQR method. `generate_football_field()` creates min/Q25/median/Q75/max valuation ranges. `llm_comp_narrative()` generates qualitative analysis. |
| **visualization.py** | `plot_financial_trends()` — grouped bar chart of metrics over years. `plot_margin_trends()` — line chart of margin evolution. `plot_anomaly_highlights()` — multi-panel charts with red markers on anomalous years. `plot_comp_radar()` — normalized spider chart comparing companies on 5 dimensions. `plot_football_field()` — horizontal bar chart with IQR/full range and current market cap line. `plot_risk_distribution()` — pie chart of risk factors by category. |
| **main.py** | CLI entry point. `run_demo()` executes a 7-step analysis (extraction → ratios → risk → MD&A → anomalies → comp analysis → charts) using mock data with rich terminal output. `run_live()` fetches real SEC filings and calls LLM APIs. Supports `--ticker`, `--peers`, `--years`, `--mode` (demo/full/extract/risk/comp), `--llm-provider`, `--output-dir`, `--no-plots`. |

## Setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set API keys for live analysis
export OPENAI_API_KEY="sk-..."
# or
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Usage

### Demo Mode (No API Keys Required)

```bash
# Full demo with charts — works out of the box
python main.py --mode demo

# Demo without charts
python main.py --mode demo --no-plots
```

### Live Analysis (Requires API Key)

```bash
# Full analysis of Apple using OpenAI
python main.py --ticker AAPL --mode full --llm-provider openai

# Comparable company analysis only
python main.py --ticker MSFT --mode comp --peers AAPL,GOOGL,AMZN,META --llm-provider openai

# Risk factor analysis using Anthropic
python main.py --ticker GOOGL --mode risk --llm-provider anthropic

# Financial extraction for last 5 years
python main.py --ticker AMZN --mode extract --years 5 --llm-provider openai
```

## Sample Output (Demo Mode)

```
╭──────────────── Financial Analyzer ────────────────╮
│ LLM Financial Document Analyzer — Demo Mode        │
│ Using mock data for AAPL with sample metrics.       │
╰────────────────────────────────────────────────────╯

1. FINANCIAL DATA EXTRACTION
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric              ┃ Value ($M) ┃ Source                      ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ revenue             │   $383,285 │ Net sales $383,285 million  │
│ net_income          │    $96,995 │ Net income $96,995 million  │
│ operating_cash_flow │   $110,543 │ Cash from operations...     │
└─────────────────────┴────────────┴─────────────────────────────┘

2. FINANCIAL RATIO ANALYSIS
  gross_margin      44.1%
  operating_margin  29.8%
  net_margin        25.3%
  roe              156.1%

6. COMPARABLE COMPANY ANALYSIS
  Implied Valuation for AAPL:
    EV/EBITDA    Implied: $2,687,132M  Current: $2,890,000M  -7.0%
    P/E          Implied: $3,386,552M  Current: $2,890,000M  +17.2%
    P/S          Implied: $2,824,163M  Current: $2,890,000M  -2.3%
```

## Generated Charts

| Chart | Description |
|---|---|
| `financial_trends.png` | Revenue, net income, cash flow grouped by year |
| `margin_trends.png` | Gross, operating, net margin evolution |
| `anomaly_highlights.png` | Metrics with red markers on anomalous years |
| `comp_radar.png` | Spider chart comparing peers on 5 dimensions |
| `football_field.png` | Valuation ranges from EV/EBITDA, P/E, P/S multiples |
| `risk_distribution.png` | Risk factor breakdown by category |

## Technical Notes

- **Mock mode**: Returns realistic AAPL FY2023 financial data and FAANG comp data — no external calls needed
- **SEC compliance**: 0.12s minimum between EDGAR requests (under SEC's 10 req/s limit)
- **Token management**: Uses tiktoken for exact token counting, chunks long documents with overlap for context continuity
- **Validation**: Automatically checks balance sheet equation (A = L + E) and FCF consistency (OCF − CapEx)
- **Retry logic**: 3 attempts with exponential backoff for API calls
- **Cost tracking**: Estimates API cost based on input/output tokens per provider
