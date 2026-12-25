"""PII detection and redaction for documents before indexing.

Pure regex — no heavy external dependencies. Call ``PIIFilter.scrub()``
on raw document text before passing it to the embedder or vector store.
"""

import re
from dataclasses import dataclass, field

from observability.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Patterns and placeholders
# ---------------------------------------------------------------------------

PII_PATTERNS: dict[str, str] = {
    "CURP":        r"\b[A-Za-z]{4}\d{6}[HMXhmx][A-Za-z]{5}[A-Za-z0-9]\d\b",
    "RFC":         r"\b[A-Za-zÑñ&]{3,4}\d{6}[A-Za-z0-9]{3}\b",
    "CLABE":       r"\b\d{18}\b",
    "PHONE_MX":    r"(?<![\w-])(?:\+?52[-.\s]?(?:1[-.\s]?)?)?(?:\(?\d{2}\)?[-.\s]\d{4}[-.\s]?\d{4}|\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{2}[-.\s]?\d{2})(?![\w-])",
    "EMAIL":       r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "PHONE_US":    r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    "SSN":         r"\b\d{3}-\d{2}-\d{4}\b",
    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
    "IP_ADDRESS":  r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
}

REDACTION_PLACEHOLDER: dict[str, str] = {
    "CURP":        "[CURP]",
    "RFC":         "[RFC]",
    "CLABE":       "[CLABE]",
    "PHONE_MX":    "[PHONE]",
    "EMAIL":       "[EMAIL]",
    "PHONE_US":    "[PHONE]",
    "SSN":         "[SSN]",
    "CREDIT_CARD": "[CREDIT_CARD]",
    "IP_ADDRESS":  "[IP]",
}

# Redaction order matters: more specific patterns must run before broader ones
# to avoid partial matches masking a more specific type.
# SSN (ddd-dd-dddd) must run before PHONE_US; CREDIT_CARD before IP_ADDRESS.
_REDACTION_ORDER: list[str] = [
    "EMAIL",
    "CURP",
    "RFC",
    "CLABE",
    "SSN",
    "CREDIT_CARD",
    "PHONE_US",
    "PHONE_MX",
    "IP_ADDRESS",
]

# Pre-compile all patterns
_COMPILED: dict[str, re.Pattern[str]] = {
    pii_type: re.compile(pattern)
    for pii_type, pattern in PII_PATTERNS.items()
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PIIResult:
    """Result returned by ``PIIFilter.scrub()``."""

    redacted_text: str
    found_types: list[str]      # e.g. ["EMAIL", "PHONE_US", "SSN"] — deduplicated
    redaction_count: int        # total number of individual replacements made


# ---------------------------------------------------------------------------
# Filter class
# ---------------------------------------------------------------------------

class PIIFilter:
    """Detect and redact PII from document text before indexing.

    Usage::

        pii_filter = PIIFilter()
        result = pii_filter.scrub(raw_text)
        if result.redaction_count:
            logger.info("pii_redacted", types=result.found_types, count=result.redaction_count)
        clean_text = result.redacted_text
    """

    def scrub(self, text: str) -> PIIResult:
        """Detect and replace all PII types in *text*.

        Parameters
        ----------
        text:
            Raw document text to sanitise.

        Returns
        -------
        PIIResult
            Redacted text, deduplicated list of detected PII type names, and
            the total count of individual replacements.
        """
        if not text:
            return PIIResult(redacted_text=text, found_types=[], redaction_count=0)

        redacted = text
        found_types: list[str] = []
        total_count = 0

        for pii_type in _REDACTION_ORDER:
            pattern = _COMPILED[pii_type]
            placeholder = REDACTION_PLACEHOLDER[pii_type]

            matches = pattern.findall(redacted)
            # findall returns a list; for groups it returns tuples — count entries
            count = len(matches)

            if count:
                redacted = pattern.sub(placeholder, redacted)
                if pii_type not in found_types:
                    found_types.append(pii_type)
                total_count += count

        if total_count:
            logger.debug(
                "pii_scrubbed",
                found_types=found_types,
                redaction_count=total_count,
            )

        return PIIResult(
            redacted_text=redacted,
            found_types=found_types,
            redaction_count=total_count,
        )

    def has_pii(self, text: str) -> bool:
        """Return ``True`` if *text* contains any detectable PII.

        This is a fast short-circuit check; it does not perform redaction.

        Parameters
        ----------
        text:
            Text to inspect.
        """
        if not text:
            return False
        return any(pattern.search(text) for pattern in _COMPILED.values())
