"""Document parsing for SEC filings and earnings transcripts."""

import re
from typing import Dict, List, Optional

import tiktoken


class DocumentParser:
    """Parses 10-K filings and earnings transcripts into structured sections."""

    # Common 10-K section headers
    SECTION_PATTERNS = {
        "business": re.compile(
            r"(?:ITEM\s+1[\.\s]*(?:—|-)?\s*BUSINESS)", re.IGNORECASE
        ),
        "risk_factors": re.compile(
            r"(?:ITEM\s+1A[\.\s]*(?:—|-)?\s*RISK\s+FACTORS)", re.IGNORECASE
        ),
        "mdna": re.compile(
            r"(?:ITEM\s+7[\.\s]*(?:—|-)?\s*MANAGEMENT)", re.IGNORECASE
        ),
        "financial_statements": re.compile(
            r"(?:ITEM\s+8[\.\s]*(?:—|-)?\s*FINANCIAL\s+STATEMENTS)", re.IGNORECASE
        ),
        "controls": re.compile(
            r"(?:ITEM\s+9A[\.\s]*(?:—|-)?\s*CONTROLS)", re.IGNORECASE
        ),
    }

    def __init__(self):
        try:
            self.tokenizer = tiktoken.encoding_for_model("gpt-4o")
        except Exception:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def parse_10k(self, raw_text: str) -> Dict[str, str]:
        """Extract key sections from a 10-K filing.

        Args:
            raw_text: Full text of the 10-K filing.

        Returns:
            Dict mapping section name to text content.
        """
        sections = {}
        section_positions = {}

        for name, pattern in self.SECTION_PATTERNS.items():
            match = pattern.search(raw_text)
            if match:
                section_positions[name] = match.start()

        # Sort by position
        sorted_sections = sorted(section_positions.items(), key=lambda x: x[1])

        for i, (name, start) in enumerate(sorted_sections):
            if i + 1 < len(sorted_sections):
                end = sorted_sections[i + 1][1]
            else:
                end = min(start + 100_000, len(raw_text))
            sections[name] = raw_text[start:end].strip()

        # If no sections found, return the whole text under 'full_text'
        if not sections:
            sections["full_text"] = raw_text[:200_000]

        return sections

    def parse_earnings_transcript(self, text: str) -> Dict[str, any]:
        """Parse an earnings call transcript into structured sections.

        Args:
            text: Raw transcript text.

        Returns:
            Dict with 'prepared_remarks', 'qa_section', 'speakers'.
        """
        result = {
            "prepared_remarks": "",
            "qa_section": "",
            "speakers": [],
        }

        # Split into prepared remarks and Q&A
        qa_pattern = re.compile(
            r"(?:QUESTION[\s-]*AND[\s-]*ANSWER|Q\s*&\s*A\s+SESSION|"
            r"QUESTIONS\s+AND\s+ANSWERS)",
            re.IGNORECASE,
        )
        qa_match = qa_pattern.search(text)

        if qa_match:
            result["prepared_remarks"] = text[:qa_match.start()].strip()
            result["qa_section"] = text[qa_match.start():].strip()
        else:
            result["prepared_remarks"] = text
            result["qa_section"] = ""

        # Extract speakers
        speaker_pattern = re.compile(
            r"^([A-Z][a-zA-Z\s\.]+?)(?:\s*[-—]\s*|\s*,\s*)"
            r"(CEO|CFO|COO|CTO|President|VP|Analyst|Director|Managing Director)",
            re.MULTILINE,
        )
        speakers = set()
        for match in speaker_pattern.finditer(text):
            name = match.group(1).strip()
            role = match.group(2).strip()
            speakers.add((name, role))

        result["speakers"] = [
            {"name": name, "role": role} for name, role in speakers
        ]

        return result

    def chunk_text(
        self, text: str, max_tokens: int = 3000, overlap_tokens: int = 200
    ) -> List[str]:
        """Split text into LLM-friendly chunks with overlap.

        Uses tiktoken for accurate token counting.

        Args:
            text: Text to split.
            max_tokens: Maximum tokens per chunk.
            overlap_tokens: Token overlap between chunks for context continuity.

        Returns:
            List of text chunks.
        """
        tokens = self.tokenizer.encode(text)

        if len(tokens) <= max_tokens:
            return [text]

        chunks = []
        start = 0
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunks.append(self.tokenizer.decode(chunk_tokens))
            if end >= len(tokens):
                break
            start = end - overlap_tokens

        return chunks

    def count_tokens(self, text: str) -> int:
        """Count tokens in a text string."""
        return len(self.tokenizer.encode(text))
