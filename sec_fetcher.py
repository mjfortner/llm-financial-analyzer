"""SEC EDGAR filing fetcher with rate limiting and caching."""

import os
import time
from typing import Optional

import requests
from bs4 import BeautifulSoup

from config import AnalyzerConfig


class SECFetcher:
    """Fetches SEC filings from EDGAR with rate-limiting compliance.

    SEC requires max 10 requests/second and a descriptive User-Agent.
    """

    EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
    EDGAR_FULL_TEXT_URL = "https://efts.sec.gov/LATEST/search-index"
    EDGAR_FILINGS_URL = "https://www.sec.gov/cgi-bin/browse-edgar"
    EDGAR_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
    MIN_REQUEST_INTERVAL = 0.12  # ~8 requests/sec to stay under limit

    def __init__(self, config: AnalyzerConfig = None):
        self.config = config or AnalyzerConfig()
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": self.config.user_agent,
            "Accept-Encoding": "gzip, deflate",
        })
        self._last_request_time = 0.0
        os.makedirs(self.config.data_dir, exist_ok=True)

    def _rate_limit(self):
        """Enforce rate limiting between requests."""
        elapsed = time.time() - self._last_request_time
        if elapsed < self.MIN_REQUEST_INTERVAL:
            time.sleep(self.MIN_REQUEST_INTERVAL - elapsed)
        self._last_request_time = time.time()

    def _cache_path(self, ticker: str, filing_type: str, year: int) -> str:
        """Generate cache file path."""
        return os.path.join(
            self.config.data_dir,
            f"{ticker}_{filing_type}_{year}.txt",
        )

    def fetch_10k(self, ticker: str, year: int) -> Optional[str]:
        """Download 10-K filing text for a given ticker and year.

        Checks local cache first. If not cached, fetches from EDGAR.

        Args:
            ticker: Company ticker symbol.
            year: Fiscal year of the filing.

        Returns:
            Raw text content of the 10-K, or None if not found.
        """
        cache = self._cache_path(ticker, "10K", year)
        if os.path.exists(cache):
            with open(cache, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()

        try:
            # Use EDGAR full-text search API
            self._rate_limit()
            params = {
                "q": f'"{ticker}" "10-K"',
                "dateRange": "custom",
                "startdt": f"{year}-01-01",
                "enddt": f"{year+1}-06-30",
                "forms": "10-K",
            }
            search_url = "https://efts.sec.gov/LATEST/search-index"
            resp = self.session.get(
                "https://efts.sec.gov/LATEST/search-index",
                params=params,
                timeout=30,
            )

            if resp.status_code != 200:
                print(f"  [SECFetcher] Search failed for {ticker} {year}: {resp.status_code}")
                return None

            # Try to find the filing URL from search results
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else None
            if data and "hits" in data and len(data["hits"].get("hits", [])) > 0:
                filing_url = data["hits"]["hits"][0].get("_source", {}).get("file_url", "")
                if filing_url:
                    self._rate_limit()
                    filing_resp = self.session.get(
                        f"https://www.sec.gov{filing_url}", timeout=30
                    )
                    if filing_resp.status_code == 200:
                        text = self._extract_text(filing_resp.text)
                        with open(cache, "w", encoding="utf-8") as f:
                            f.write(text)
                        return text

            print(f"  [SECFetcher] No 10-K found for {ticker} {year}")
            return None

        except Exception as e:
            print(f"  [SECFetcher] Error fetching {ticker} {year}: {e}")
            return None

    def _extract_text(self, html_content: str) -> str:
        """Extract clean text from HTML filing content."""
        soup = BeautifulSoup(html_content, "lxml")
        for tag in soup(["script", "style", "meta", "link"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        # Clean up excessive whitespace
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(line for line in lines if line)
        return text

    def fetch_earnings_transcript(
        self, ticker: str, quarter: int, year: int
    ) -> Optional[str]:
        """Load earnings transcript from local file.

        Earnings transcripts are typically not freely available via API,
        so this loads from a local file if available.

        Args:
            ticker: Company ticker.
            quarter: Quarter number (1-4).
            year: Fiscal year.

        Returns:
            Transcript text, or None.
        """
        path = os.path.join(
            self.config.data_dir,
            f"{ticker}_earnings_Q{quarter}_{year}.txt",
        )
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return None
