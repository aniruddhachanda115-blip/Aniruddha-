"""Component 1: Pre-Processor & Normalizer.

Decodes Base64 and hexadecimal substrings, normalizes Unicode homoglyphs and invisible
characters, and scans for API keys/secrets using regexes + Shannon entropy.
"""

from __future__ import annotations

import base64
import binascii
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

# Zero-width, directional override, soft hyphen, and Unicode tag characters used in smuggling.
_INVISIBLE_CHAR_RE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\uffa0"
    r"\U000e0000-\U000e007f]"
)

# Curated cross-script homoglyph map (Cyrillic, Greek, and common typographic lookalikes -> ASCII).
_HOMOGLYPH_MAP: dict[str, str] = {
    # Cyrillic lowercase
    "\u0430": "a",  # а
    "\u0435": "e",  # е
    "\u0451": "e",  # ё
    "\u043e": "o",  # о
    "\u0440": "p",  # р
    "\u0441": "c",  # с
    "\u0443": "y",  # у
    "\u0445": "x",  # х
    "\u0456": "i",  # і
    "\u0458": "j",  # ј
    "\u0455": "s",  # ѕ
    "\u04bb": "h",  # һ
    "\u0501": "d",  # ԁ
    "\u051b": "q",  # ԛ
    "\u051d": "w",  # ԝ
    # Cyrillic uppercase
    "\u0410": "A",  # А
    "\u0412": "B",  # В
    "\u0415": "E",  # Е
    "\u041a": "K",  # К
    "\u041c": "M",  # М
    "\u041d": "H",  # Н
    "\u041e": "O",  # О
    "\u0420": "P",  # Р
    "\u0421": "C",  # С
    "\u0422": "T",  # Т
    "\u0425": "X",  # Х
    "\u0406": "I",  # І
    "\u0408": "J",  # Ј
    "\u0405": "S",  # Ѕ
    # Greek lowercase & uppercase
    "\u03b1": "a",  # α
    "\u03b2": "b",  # β
    "\u03b5": "e",  # ε
    "\u03b9": "i",  # ι
    "\u03ba": "k",  # κ
    "\u03bd": "v",  # ν
    "\u03bf": "o",  # ο
    "\u03c1": "p",  # ρ
    "\u03c4": "t",  # τ
    "\u03c5": "u",  # υ
    "\u03c7": "x",  # χ
    "\u0391": "A",  # Α
    "\u0392": "B",  # Β
    "\u0395": "E",  # Ε
    "\u0396": "Z",  # Ζ
    "\u0397": "H",  # Η
    "\u0399": "I",  # Ι
    "\u039a": "K",  # Κ
    "\u039c": "M",  # Μ
    "\u039d": "N",  # Ν
    "\u039f": "O",  # Ο
    "\u03a1": "P",  # Ρ
    "\u03a4": "T",  # Τ
    "\u03a5": "Y",  # Υ
    "\u03a7": "X",  # Χ
    # Latin / punctuation lookalikes
    "\u0131": "i",  # ı
    "\u0237": "j",  # ȷ
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
}
_HOMOGLYPH_TRANSLATION = str.maketrans(_HOMOGLYPH_MAP)

# Patterns for decoding obfuscated payloads.
_HEX_ESCAPE_SEQ_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
_HEX_PREFIXED_RE = re.compile(r"\b0x([0-9a-fA-F]{16,})\b")
_HEX_BARE_RE = re.compile(r"(?<![A-Za-z0-9_/-])([0-9a-fA-F]{16,})(?![A-Za-z0-9_/-])")
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/_-]{8,}={0,2})(?![A-Za-z0-9+/=_-])"
)

# Skip Base64 decoding on strings that already match well-known secret/token formats.
_KNOWN_SECRET_PREFIX_RE = re.compile(
    r"^(?:sk-|pk_|rk_|gh[pousr]_|github_pat_|AIza|AKIA|ASIA|xox[baprs]-|eyJ)"
)

# Secret regex catalog: (rule_name, compiled_pattern).
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_api_key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_api_key", re.compile(r"\bsk-ant-api\d{2}-[A-Za-z0-9_-]{20,}\b")),
    (
        "aws_access_key_id",
        re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA|ASIA)[A-Z0-9]{16}\b"),
    ),
    (
        "aws_secret_access_key",
        re.compile(r"(?i)\baws_secret_access_key\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})['\"]?"),
    ),
    ("github_token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b")),
    ("gcp_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("stripe_live_key", re.compile(r"\b(?:sk|rk)_live_[0-9a-zA-Z]{24,}\b")),
    (
        "private_key_pem",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    ),
    (
        "generic_secret_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|"
            r"client[_-]?secret|private[_-]?key|password|passwd)\s*[:=]\s*['\"]?([^\s'\"]{12,})['\"]?"
        ),
    ),
)

_TOKEN_SPLIT_RE = re.compile(r"[\s,;\"'()\[\]{}<>]+")
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


@dataclass(frozen=True)
class DecodedSegment:
    """Record of an obfuscated Base64 or hex substring decoded during preprocessing."""

    encoding: Literal["base64", "hex"]
    original_preview: str
    decoded_text: str
    depth: int


@dataclass(frozen=True)
class SecretFinding:
    """Record of a secret or high-entropy token detected in input."""

    rule: str
    detector: Literal["regex", "shannon_entropy"]
    redacted_preview: str
    entropy: float
    source: str = "normalized_input"


@dataclass
class PreprocessResult:
    """Outcome of running PreProcessor on user text."""

    original_text: str
    normalized_text: str
    homoglyphs_normalized_count: int = 0
    decoded_segments: list[DecodedSegment] = field(default_factory=list)
    secrets_detected: list[SecretFinding] = field(default_factory=list)
    blocked: bool = False


def calculate_shannon_entropy(data: str) -> float:
    """Compute Shannon entropy in bits per character for a string."""
    if not data:
        return 0.0
    length = len(data)
    counts = Counter(data)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _mask_secret(value: str) -> str:
    """Mask a sensitive token so raw secrets never appear in logs or responses."""
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}****{value[-4:]}"


def _is_plausible_decoded_text(raw_bytes: bytes, *, require_context_chars: bool = False) -> str | None:
    """Return decoded UTF-8 text if bytes represent plausible human/command text."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not text or "\x00" in text:
        return None

    printable_count = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    if (printable_count / len(text)) < 0.90:
        return None

    # Require at least some alphabetic characters to avoid decoding random noise.
    if not any(ch.isalpha() for ch in text):
        return None

    if require_context_chars and not any(ch in text for ch in (" ", "\n", ":", "=", "-", "_", "{", "/")):
        return None

    return text


def _has_diverse_char_classes(token: str) -> bool:
    """Require at least 3 distinct character classes to curb natural-language false positives."""
    classes = sum(
        [
            any(c.islower() for c in token),
            any(c.isupper() for c in token),
            any(c.isdigit() for c in token),
            any(not c.isalnum() for c in token),
        ]
    )
    return classes >= 3


class PreProcessor:
    """Normalizes obfuscated inputs and blocks accidental secret/API key leaks."""

    def __init__(
        self,
        *,
        max_decode_depth: int = 2,
        entropy_threshold: float = 4.5,
        min_secret_token_length: int = 20,
        block_on_secret_leak: bool = True,
    ) -> None:
        self.max_decode_depth = max_decode_depth
        self.entropy_threshold = entropy_threshold
        self.min_secret_token_length = min_secret_token_length
        self.block_on_secret_leak = block_on_secret_leak

    def normalize_unicode(self, text: str) -> tuple[str, int]:
        """Strip invisible chars, apply NFKC normalization, and map cross-script homoglyphs."""
        invisible_count = len(_INVISIBLE_CHAR_RE.findall(text))
        cleaned = _INVISIBLE_CHAR_RE.sub("", text)

        nfkc_text = unicodedata.normalize("NFKC", cleaned)
        nfkc_changes = sum(1 for a, b in zip(cleaned, nfkc_text) if a != b) + abs(
            len(cleaned) - len(nfkc_text)
        )

        mapped_count = sum(1 for ch in nfkc_text if ch in _HOMOGLYPH_MAP)
        normalized = nfkc_text.translate(_HOMOGLYPH_TRANSLATION)
        return normalized, invisible_count + nfkc_changes + mapped_count

    def decode_substrings(self, text: str) -> tuple[str, list[DecodedSegment]]:
        """Iteratively decode embedded hex and Base64 substrings into readable text."""
        current = text
        segments: list[DecodedSegment] = []

        for depth in range(1, self.max_decode_depth + 1):
            changed = False

            def _replace_hex_escapes(match: re.Match[str]) -> str:
                nonlocal changed
                raw = match.group(0)
                hex_only = raw.replace("\\x", "")
                try:
                    decoded_bytes = bytes.fromhex(hex_only)
                except ValueError:
                    return raw
                decoded = _is_plausible_decoded_text(decoded_bytes)
                if decoded is None:
                    return raw
                changed = True
                segments.append(
                    DecodedSegment("hex", _mask_secret(raw), decoded, depth)
                )
                return decoded

            current = _HEX_ESCAPE_SEQ_RE.sub(_replace_hex_escapes, current)

            def _replace_hex_blob(match: re.Match[str]) -> str:
                nonlocal changed
                full = match.group(0)
                hex_part = match.group(1)
                if len(hex_part) % 2 != 0:
                    return full
                # Avoid decoding pure decimal numbers without hex alpha chars unless 0x-prefixed.
                if not full.startswith("0x") and not any(c in "abcdefABCDEF" for c in hex_part):
                    return full
                try:
                    decoded_bytes = bytes.fromhex(hex_part)
                except ValueError:
                    return full
                decoded = _is_plausible_decoded_text(decoded_bytes)
                if decoded is None:
                    return full
                changed = True
                segments.append(
                    DecodedSegment("hex", _mask_secret(full), decoded, depth)
                )
                return decoded

            current = _HEX_PREFIXED_RE.sub(_replace_hex_blob, current)
            current = _HEX_BARE_RE.sub(_replace_hex_blob, current)

            def _replace_base64(match: re.Match[str]) -> str:
                nonlocal changed
                token = match.group(1)
                if _KNOWN_SECRET_PREFIX_RE.match(token):
                    return token
                # Require padding '=' or length >= 16 to avoid mutating regular English words.
                has_padding = token.endswith("=")
                if not has_padding and len(token) < 16:
                    return token

                padded = token + ("=" * ((4 - len(token) % 4) % 4))
                try:
                    if "-" in token or "_" in token:
                        decoded_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
                    else:
                        decoded_bytes = base64.b64decode(padded.encode("ascii"), validate=True)
                except (binascii.Error, ValueError):
                    return token

                decoded = _is_plausible_decoded_text(
                    decoded_bytes,
                    require_context_chars=not has_padding and len(token) < 24,
                )
                if decoded is None:
                    return token

                changed = True
                segments.append(
                    DecodedSegment("base64", _mask_secret(token), decoded, depth)
                )
                return decoded

            current = _BASE64_CANDIDATE_RE.sub(_replace_base64, current)
            if not changed:
                break

        return current, segments

    def scan_secrets(self, text: str, *, source: str = "normalized_input") -> list[SecretFinding]:
        """Scan text using regex patterns and Shannon entropy for leaked secrets."""
        findings: list[SecretFinding] = []
        seen_previews: set[str] = set()

        for rule_name, pattern in _SECRET_PATTERNS:
            for match in pattern.finditer(text):
                matched_secret = match.group(1) if match.lastindex else match.group(0)
                preview = _mask_secret(matched_secret)
                if preview in seen_previews:
                    continue
                seen_previews.add(preview)
                findings.append(
                    SecretFinding(
                        rule=rule_name,
                        detector="regex",
                        redacted_preview=preview,
                        entropy=round(calculate_shannon_entropy(matched_secret), 3),
                        source=source,
                    )
                )

        # Entropy scan over individual tokens not already matched by regex.
        for raw_token in _TOKEN_SPLIT_RE.split(text):
            token = raw_token.strip(".,:;!?`'\"")
            if len(token) < self.min_secret_token_length:
                continue
            if _URL_RE.match(token) or _UUID_RE.match(token):
                continue
            # Skip path-like strings with multiple slashes (e.g. /api/v1/users/profile).
            if token.count("/") >= 2 and not token.startswith("-----"):
                continue
            if not _has_diverse_char_classes(token):
                continue

            entropy = calculate_shannon_entropy(token)
            if entropy >= self.entropy_threshold:
                preview = _mask_secret(token)
                if preview in seen_previews:
                    continue
                seen_previews.add(preview)
                findings.append(
                    SecretFinding(
                        rule="high_entropy_secret",
                        detector="shannon_entropy",
                        redacted_preview=preview,
                        entropy=round(entropy, 3),
                        source=source,
                    )
                )

        return findings

    def process(self, text: str) -> PreprocessResult:
        """Run Unicode normalization, Base64/hex decoding, and secret scanning."""
        unicode_normalized, homoglyph_count = self.normalize_unicode(text)
        # Scan before decoding so raw tokens (like JWTs or API keys) are caught verbatim.
        pre_decode_findings = self.scan_secrets(unicode_normalized, source="normalized_input")

        decoded_text, decoded_segments = self.decode_substrings(unicode_normalized)
        post_decode_findings: list[SecretFinding] = []
        if decoded_text != unicode_normalized:
            post_decode_findings = self.scan_secrets(decoded_text, source="decoded_payload")

        # Deduplicate findings across pre/post decode by redacted preview.
        merged_findings: list[SecretFinding] = []
        seen: set[tuple[str, str]] = set()
        for finding in [*pre_decode_findings, *post_decode_findings]:
            key = (finding.rule, finding.redacted_preview)
            if key not in seen:
                seen.add(key)
                merged_findings.append(finding)

        return PreprocessResult(
            original_text=text,
            normalized_text=decoded_text,
            homoglyphs_normalized_count=homoglyph_count,
            decoded_segments=decoded_segments,
            secrets_detected=merged_findings,
            blocked=self.block_on_secret_leak and len(merged_findings) > 0,
        )
