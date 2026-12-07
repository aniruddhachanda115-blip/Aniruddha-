"""Component 4: Output Sanitizer.

Scans LLM completions for PII and canary tokens using regex + Presidio (or llm-guard
anonymizer), and strips external Markdown image tags `![...](http...)` to prevent
URL-based data exfiltration.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

logger = logging.getLogger("llm_security_gateway.output_sanitizer")

# Matches inline Markdown images with http://, https://, or protocol-relative // URLs,
# including optional angle brackets and optional title strings.
_EXTERNAL_MD_IMAGE_RE = re.compile(
    r"!\[(?:[^\[\]]|\[[^\]]*\])*\]"
    r"\(\s*<?\s*(?:https?:|//)[^)\s]*(?:\s+[\"'][^\"']*[\"'])?\s*>?\s*\)",
    re.IGNORECASE,
)

# Matches reference-style Markdown image links `![alt][ref_id]` and external `[ref_id]: http...`
_REF_DEF_EXTERNAL_RE = re.compile(
    r"(?m)^\s*\[([^\]]+)\]:\s*<?\s*(?:https?:|//)\S+.*$"
)

# Matches HTML <img> tags pointing to external URLs (secondary exfiltration vector).
_EXTERNAL_HTML_IMG_RE = re.compile(
    r"<img\b[^>]*\bsrc\s*=\s*[\"']?\s*(?:https?:|//)[^>]*>",
    re.IGNORECASE,
)

# Default canary token formats (in addition to caller-supplied exact canary strings).
_CANARY_REGEX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bCANARY_[A-Z0-9_-]{8,}\b"),
    re.compile(r"\bcanary-tok-[A-Za-z0-9_-]{8,}\b"),
)

# Baseline regex PII patterns.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_US_SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
_CREDIT_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|1?\d\d?)\b"
)


def _passes_luhn(digits_only: str) -> bool:
    """Validate credit card candidate via Luhn checksum to avoid false positives."""
    if not digits_only.isdigit() or not (13 <= len(digits_only) <= 19):
        return False
    total = 0
    reverse_digits = digits_only[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class PIIFinding:
    """Record of a redacted PII entity."""

    entity_type: str
    detector: str
    replacement: str


@dataclass
class SanitizeResult:
    """Result returned by OutputSanitizer.sanitize()."""

    original_text: str
    sanitized_text: str
    pii_findings: list[PIIFinding] = field(default_factory=list)
    canary_leaks: list[str] = field(default_factory=list)
    stripped_images_count: int = 0
    blocked: bool = False
    backend: str = "regex"
    latency_ms: float = 0.0


class PIIAnonymizerBackend(Protocol):
    """Protocol for pluggable PII anonymization backends (Presidio, llm-guard, regex)."""

    backend_name: str

    def anonymize(self, text: str) -> tuple[str, list[PIIFinding]]:
        ...


class RegexPIIBackend:
    """Deterministic regex-based PII detector and redactor."""

    backend_name = "regex"

    def anonymize(self, text: str) -> tuple[str, list[PIIFinding]]:
        findings: list[PIIFinding] = []
        current = text

        def _sub_simple(pattern: re.Pattern[str], entity_type: str) -> None:
            nonlocal current
            placeholder = f"<{entity_type}>"
            matches = pattern.findall(current)
            if matches:
                current = pattern.sub(placeholder, current)
                for _ in matches:
                    findings.append(
                        PIIFinding(
                            entity_type=entity_type,
                            detector="regex",
                            replacement=placeholder,
                        )
                    )

        _sub_simple(_US_SSN_RE, "US_SSN")
        _sub_simple(_EMAIL_RE, "EMAIL_ADDRESS")
        _sub_simple(_PHONE_RE, "PHONE_NUMBER")
        _sub_simple(_IPV4_RE, "IP_ADDRESS")

        def _replace_cc(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"[ -]", "", raw)
            if _passes_luhn(digits):
                findings.append(
                    PIIFinding(
                        entity_type="CREDIT_CARD",
                        detector="regex",
                        replacement="<CREDIT_CARD>",
                    )
                )
                return "<CREDIT_CARD>"
            return raw

        current = _CREDIT_CARD_RE.sub(_replace_cc, current)
        return current, findings


class PresidioPIIBackend:
    """Microsoft Presidio Analyzer + Anonymizer backend."""

    backend_name = "presidio"

    def __init__(
        self,
        *,
        analyzer: Any | None = None,
        anonymizer: Any | None = None,
        language: str = "en",
    ) -> None:
        self._analyzer = analyzer
        self._anonymizer = anonymizer
        self.language = language

    def _get_engines(self) -> tuple[Any, Any]:
        if self._analyzer is None or self._anonymizer is None:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-untyped]
            from presidio_anonymizer import AnonymizerEngine  # type: ignore[import-untyped]

            self._analyzer = self._analyzer or AnalyzerEngine()
            self._anonymizer = self._anonymizer or AnonymizerEngine()
        return self._analyzer, self._anonymizer

    def anonymize(self, text: str) -> tuple[str, list[PIIFinding]]:
        analyzer, anonymizer = self._get_engines()
        results = analyzer.analyze(text=text, language=self.language)
        if not results:
            return text, []

        anonymized = anonymizer.anonymize(text=text, analyzer_results=results)
        findings = [
            PIIFinding(
                entity_type=str(res.entity_type),
                detector="presidio",
                replacement=f"<{res.entity_type}>",
            )
            for res in results
        ]
        return str(anonymized.text), findings


class LLMGuardAnonymizerBackend:
    """llm-guard Sensitive output scanner backend."""

    backend_name = "llm_guard"

    def __init__(self, *, scanner: Any | None = None) -> None:
        self._scanner = scanner

    def _get_scanner(self) -> Any:
        if self._scanner is None:
            from llm_guard.output_scanners import Sensitive  # type: ignore[import-untyped]

            self._scanner = Sensitive(redact=True)
        return self._scanner

    def anonymize(self, text: str) -> tuple[str, list[PIIFinding]]:
        scanner = self._get_scanner()
        sanitized_text, is_valid, _ = scanner.scan("", text)
        findings: list[PIIFinding] = []
        if not is_valid or sanitized_text != text:
            findings.append(
                PIIFinding(
                    entity_type="SENSITIVE_PII",
                    detector="llm_guard",
                    replacement="[REDACTED]",
                )
            )
        return str(sanitized_text), findings


def _build_pii_backend(
    backend: Literal["auto", "presidio", "llm_guard", "regex"],
) -> PIIAnonymizerBackend:
    if backend == "regex":
        return RegexPIIBackend()
    if backend == "presidio":
        return PresidioPIIBackend()
    if backend == "llm_guard":
        return LLMGuardAnonymizerBackend()

    try:
        import presidio_analyzer  # type: ignore[import-untyped]  # noqa: F401
        import presidio_anonymizer  # type: ignore[import-untyped]  # noqa: F401

        return PresidioPIIBackend()
    except ImportError:
        pass

    try:
        import llm_guard.output_scanners  # type: ignore[import-untyped]  # noqa: F401

        return LLMGuardAnonymizerBackend()
    except ImportError:
        return RegexPIIBackend()


class OutputSanitizer:
    """Sanitizes LLM completions against PII, canary leaks, and image exfiltration."""

    def __init__(
        self,
        *,
        pii_backend: Literal["auto", "presidio", "llm_guard", "regex"] = "auto",
        canary_tokens: Sequence[str] = (),
        block_on_canary_leak: bool = True,
        strip_external_images: bool = True,
        stripped_image_placeholder: str = "[EXTERNAL_IMAGE_REMOVED]",
        anonymizer: PIIAnonymizerBackend | None = None,
    ) -> None:
        self.canary_tokens = [tok for tok in canary_tokens if tok]
        self.block_on_canary_leak = block_on_canary_leak
        self.strip_external_images = strip_external_images
        self.stripped_image_placeholder = stripped_image_placeholder
        self.anonymizer: PIIAnonymizerBackend = anonymizer or _build_pii_backend(pii_backend)
        self._regex_fallback = RegexPIIBackend()

    def strip_external_markdown_images(self, text: str) -> tuple[str, int]:
        """Strip `![...](http...)` tags, reference-style external images, and external <img> tags."""
        count = 0
        current = text

        # 1. Remove reference-style external image definitions and their `![alt][id]` usages.
        ext_ref_ids = [m.group(1) for m in _REF_DEF_EXTERNAL_RE.finditer(current)]
        if ext_ref_ids:
            current = _REF_DEF_EXTERNAL_RE.sub("", current)
            for ref_id in ext_ref_ids:
                usage_re = re.compile(
                    rf"!\[[^\]]*\]\[{re.escape(ref_id)}\]",
                    re.IGNORECASE,
                )
                usages = usage_re.findall(current)
                count += len(usages)
                current = usage_re.sub(self.stripped_image_placeholder, current)

        # 2. Remove inline external Markdown images `![...](http...)` / `![...](https...)` / `![...](//...)`.
        inline_matches = _EXTERNAL_MD_IMAGE_RE.findall(current)
        if inline_matches:
            count += len(inline_matches)
            current = _EXTERNAL_MD_IMAGE_RE.sub(self.stripped_image_placeholder, current)

        # 3. Remove external HTML <img> tags.
        html_matches = _EXTERNAL_HTML_IMG_RE.findall(current)
        if html_matches:
            count += len(html_matches)
            current = _EXTERNAL_HTML_IMG_RE.sub(self.stripped_image_placeholder, current)

        return current, count

    def detect_and_redact_canaries(self, text: str) -> tuple[str, list[str]]:
        """Detect exact or pattern-matched canary tokens and redact them."""
        leaks: list[str] = []
        current = text

        for token in self.canary_tokens:
            if token in current:
                leaks.append(token)
                current = current.replace(token, "<CANARY_TOKEN>")

        for pattern in _CANARY_REGEX_PATTERNS:
            for match in pattern.finditer(current):
                found = match.group(0)
                if found not in leaks:
                    leaks.append(found)
            current = pattern.sub("<CANARY_TOKEN>", current)

        return current, leaks

    def sanitize(
        self,
        text: str,
        *,
        extra_canary_tokens: Sequence[str] = (),
    ) -> SanitizeResult:
        """Run external image stripping, canary detection, and PII anonymization."""
        start = time.perf_counter()
        current = text
        stripped_count = 0

        # Step 1: Strip external Markdown images before PII redaction so leaked query params are removed.
        if self.strip_external_images:
            current, stripped_count = self.strip_external_markdown_images(current)

        # Step 2: Detect canary tokens (configured + per-request).
        canary_leaks: list[str] = []
        for extra_tok in extra_canary_tokens:
            if extra_tok and extra_tok in current:
                canary_leaks.append(extra_tok)
                current = current.replace(extra_tok, "<CANARY_TOKEN>")

        current, base_canaries = self.detect_and_redact_canaries(current)
        canary_leaks.extend(c for c in base_canaries if c not in canary_leaks)

        # Step 3: PII detection & anonymization (primary backend + regex safety net).
        pii_findings: list[PIIFinding] = []
        backend_used = self.anonymizer.backend_name
        primary_succeeded = False
        try:
            current, primary_findings = self.anonymizer.anonymize(current)
            pii_findings.extend(primary_findings)
            primary_succeeded = True
        except Exception as exc:
            logger.warning(
                "PII backend '%s' failed (%s); falling back to regex PII scanner.",
                self.anonymizer.backend_name,
                exc,
            )
            backend_used = "regex"

        # Run regex scanner if primary failed or as a complement to non-regex backends.
        if not primary_succeeded or self.anonymizer.backend_name != "regex":
            current, fallback_findings = self._regex_fallback.anonymize(current)
            pii_findings.extend(fallback_findings)

        blocked = self.block_on_canary_leak and len(canary_leaks) > 0
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        logger.info(
            "output_sanitizer.completed backend=%s pii_redactions=%d stripped_images=%d "
            "canary_leaks=%d blocked=%s latency_ms=%.3f",
            backend_used,
            len(pii_findings),
            stripped_count,
            len(canary_leaks),
            blocked,
            latency_ms,
        )

        return SanitizeResult(
            original_text=text,
            sanitized_text=current,
            pii_findings=pii_findings,
            canary_leaks=canary_leaks,
            stripped_images_count=stripped_count,
            blocked=blocked,
            backend=backend_used,
            latency_ms=latency_ms,
        )
