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

_FECHA = r"\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"  # AAMMDD posible: «ABC123456XYZ» no es un RFC
_S = r"(?:\s?[-–.]\s?|\s)?"
_LADO, _FIN = r"(?<![\w-])", r"(?![\w-])"
_OCT = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"

PII_PATTERNS: dict[str, str] = {
    "EMAIL":       r"(?<![\w.%+-])[\w.%+-]{1,64}@(?:[\w-]{1,63}\.){1,8}[^\W\d_]{2,63}",
    "CURP":        rf"(?i)\b[A-Z]{{4}}[- ]?{_FECHA}[- ]?[HMX][A-Z]{{5}}[- ]?[A-Z0-9]\d\b",
    "RFC":         rf"(?i:\b[A-ZÑ&]{{3,4}}-?{_FECHA}-?[A-Z0-9]{{3}}\b)|\b[A-ZÑ&]{{3,4}} {_FECHA} [A-Z0-9]{{3}}\b",
    "CLABE":       rf"{_LADO}\d{{3}}{_S}\d{{3}}{_S}\d{{11}}{_S}\d{_FIN}|{_LADO}(?:\d{{4}}{_S}){{4}}\d{{2}}{_FIN}",
    "PHONE_US":    r"\b(\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
    # 55 1234 5678 · (55)12345678 · 443 123 45 67 · 55 12 34 56 78 · con o sin +52
    "PHONE_MX":    rf"(?<![A-Za-z0-9-])(?:\+?52{_S}(?:1{_S})?)?(?:\(?\d{{2}}\)?{_S}(?:\d{{4}}{_S}\d{{4}}|\d{{3}}{_S}\d{{3}}{_S}\d{{2}})|\(?\d{{3}}\)?{_S}\d{{3}}{_S}\d{{2}}{_S}\d{{2}}|\d{{2}}(?:{_S}\d{{2}}){{4}}(?!\s?(?:mm|cm|m|kg|g|l|%)\b))(?![\d-])"
                   r"|\+\d{1,3}(?:[\s.-]?\d){7,12}(?!\d)",
    "SSN":         r"\b\d{3}-\d{2}-\d{4}\b",
    "CREDIT_CARD": r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b3[47]\d{2}[-\s]?\d{6}[-\s]?\d{5}\b",
    "IP_ADDRESS":  rf"(?<![\w.]){_OCT}(?:\.{_OCT}){{3}}(?![\w.]*\d)|(?<![\w:])(?:[0-9A-Fa-f]{{1,4}}:){{4,7}}[0-9A-Fa-f:]*[0-9A-Fa-f]{{1,4}}",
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
