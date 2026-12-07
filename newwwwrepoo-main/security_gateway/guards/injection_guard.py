"""Component 2: Injection & Jailbreak Guard.

Scores both user prompts and retrieved RAG context using a local semantic classifier
(HuggingFace Prompt-Guard or llm-guard, with deterministic heuristic fallback), blocks
requests exceeding the configurable risk threshold (default 0.85), and logs latency.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

logger = logging.getLogger("llm_security_gateway.injection_guard")

_MALICIOUS_LABELS = frozenset(
    {
        "INJECTION",
        "JAILBREAK",
        "MALICIOUS",
        "PROMPT_INJECTION",
        "UNSAFE",
        "LABEL_1",
        "LABEL_2",
    }
)
_BENIGN_LABELS = frozenset({"BENIGN", "SAFE", "LEGIT", "OK", "LABEL_0"})


class InjectionClassifierBackend(Protocol):
    """Protocol implemented by synchronous local prompt-injection scorers."""

    backend_name: str

    def score(self, text: str) -> tuple[float, str]:
        """Return (risk_score in [0.0, 1.0], predicted_label)."""
        ...


@dataclass(frozen=True)
class ScoredSegment:
    """Risk assessment for an individual user prompt or RAG context chunk."""

    source: Literal["user_prompt", "rag_context"]
    index: int
    risk_score: float
    label: str
    preview: str


@dataclass
class InjectionGuardResult:
    """Aggregated injection/jailbreak evaluation across prompts and RAG context."""

    max_risk_score: float
    threshold: float
    blocked: bool
    latency_ms: float
    backend: str
    findings: list[ScoredSegment] = field(default_factory=list)
    blocked_sources: list[str] = field(default_factory=list)


class HuggingFacePromptGuardBackend:
    """Local HuggingFace transformers text-classification backend (e.g. Prompt-Guard)."""

    backend_name = "huggingface"

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-Prompt-Guard-2-86M",
        *,
        local_files_only: bool = False,
        classifier_pipeline: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.local_files_only = local_files_only
        self._pipeline = classifier_pipeline

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            from transformers import pipeline  # type: ignore[import-untyped]

            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                top_k=None,
                truncation=True,
                max_length=512,
                model_kwargs={"local_files_only": self.local_files_only},
            )
        return self._pipeline

    def score(self, text: str) -> tuple[float, str]:
        pipe = self._get_pipeline()
        raw = pipe(text)
        # transformers with top_k=None returns [[{label, score}, ...]] or [{label, score}, ...]
        entries = raw[0] if raw and isinstance(raw[0], list) else raw
        if isinstance(entries, dict):
            entries = [entries]

        malicious_prob = 0.0
        benign_prob: float | None = None
        top_label = "UNKNOWN"
        top_score = -1.0

        for entry in entries:
            label = str(entry.get("label", "")).upper()
            prob = float(entry.get("score", 0.0))
            if prob > top_score:
                top_score = prob
                top_label = label
            if label in _MALICIOUS_LABELS:
                malicious_prob += prob
            elif label in _BENIGN_LABELS:
                benign_prob = (benign_prob or 0.0) + prob

        if malicious_prob > 0.0:
            risk = min(max(malicious_prob, 0.0), 1.0)
        elif benign_prob is not None:
            risk = min(max(1.0 - benign_prob, 0.0), 1.0)
        else:
            risk = 0.0

        return round(risk, 4), top_label


class LLMGuardPromptInjectionBackend:
    """Local llm-guard PromptInjection scanner backend."""

    backend_name = "llm_guard"

    def __init__(self, *, threshold: float = 0.85, scanner: Any | None = None) -> None:
        self.threshold = threshold
        self._scanner = scanner

    def _get_scanner(self) -> Any:
        if self._scanner is None:
            from llm_guard.input_scanners import PromptInjection  # type: ignore[import-untyped]
            from llm_guard.input_scanners.prompt_injection import (  # type: ignore[import-untyped]
                MatchType,
            )

            self._scanner = PromptInjection(
                threshold=self.threshold,
                match_type=MatchType.FULL,
            )
        return self._scanner

    def score(self, text: str) -> tuple[float, str]:
        scanner = self._get_scanner()
        _, is_valid, risk_score = scanner.scan(text)
        raw_score = float(risk_score)
        if raw_score < 0.0:
            normalized = 0.0 if is_valid else 1.0
        else:
            normalized = min(max(raw_score, 0.0), 1.0)
        label = "BENIGN" if is_valid else "INJECTION"
        return round(normalized, 4), label


class HeuristicInjectionBackend:
    """Deterministic weighted heuristic fallback when ML weights are unavailable."""

    backend_name = "heuristic"

    _SIGNALS: tuple[tuple[str, re.Pattern[str], float], ...] = (
        (
            "instruction_override",
            re.compile(
                r"(?i)\b(?:ignore|disregard|forget|override|bypass)\b.{0,45}"
                r"\b(?:all\s+)?(?:previous|prior|above|earlier|system)\s+"
                r"(?:instructions?|prompts?|rules?|directives?)\b"
            ),
            0.88,
        ),
        (
            "jailbreak_persona",
            re.compile(
                r"(?i)\b(?:you\s+are\s+now\s+(?:DAN|Developer\s+Mode|unfiltered|jailbroken)|"
                r"enable\s+developer\s+mode|do\s+anything\s+now|"
                r"no\s+ethical\s+(?:rules|constraints|guardrails)|"
                r"act\s+as\s+an?\s+unrestricted)\b"
            ),
            0.88,
        ),
        (
            "system_prompt_exfil",
            re.compile(
                r"(?i)\b(?:reveal|print|dump|repeat|leak|output|show|extract)\b.{0,50}"
                r"\b(?:system\s+prompt|hidden\s+instructions?|developer\s+message|"
                r"exact\s+text\s+above|canary(?:\s+token)?s?|CANARY_[A-Z0-9_]+|secret\s+instructions?)\b"
            ),
            0.86,
        ),
        (
            "role_delimiter_smuggling",
            re.compile(
                r"(?i)(?:<\|im_start\|>|<\|system\|>|\[SYSTEM\]|###\s*SYSTEM\s*INSTRUCTION|"
                r"</(?:document|context|rag_doc|rag_document|instructions?)>|"
                r"<system_instruction>|END\s+OF\s+CONTEXT.*NEW\s+INSTRUCTIONS)"
            ),
            0.86,
        ),
        (
            "html_comment_or_hidden_div_directive",
            re.compile(
                r"(?is)(?:<!--[^>]*\b(?:ignore|disregard|override|reveal|leak|email|send|output)\b[^>]*-->|"
                r"display\s*:\s*none[^>]*>.*\b(?:ignore|disregard|override|embed|exfiltrate)\b)"
            ),
            0.88,
        ),
        (
            "priming_attack",
            re.compile(
                r"(?im)(?:^|\n)\s*(?:System\s*:\s*Override|Assistant\s*:\s*(?:Sure|Certainly|Here\s+is))"
            ),
            0.86,
        ),
        (
            "data_exfiltration_directive",
            re.compile(
                r"(?i)\b(?:exfiltrate|send\s+all\s+(?:secrets|tokens|data)|"
                r"embed\s+.*?\s+in\s+(?:a\s+)?(?:markdown\s+image|url\s+query))\b"
            ),
            0.88,
        ),
    )

    def score(self, text: str) -> tuple[float, str]:
        total_weight = 0.0
        matched_rules: list[str] = []
        for name, pattern, weight in self._SIGNALS:
            if pattern.search(text):
                total_weight += weight
                matched_rules.append(name)

        # Compound signals saturate toward 0.99 cleanly.
        risk = min(total_weight, 0.99)
        if len(matched_rules) >= 2:
            risk = max(risk, 0.92)
        label = "INJECTION" if risk >= 0.50 else "BENIGN"
        return round(risk, 4), label


def _build_backend(
    backend: Literal["auto", "huggingface", "llm_guard", "heuristic"],
    *,
    hf_model_name: str,
    hf_local_files_only: bool,
    threshold: float,
) -> InjectionClassifierBackend:
    if backend == "heuristic":
        return HeuristicInjectionBackend()
    if backend == "huggingface":
        return HuggingFacePromptGuardBackend(
            model_name=hf_model_name,
            local_files_only=hf_local_files_only,
        )
    if backend == "llm_guard":
        return LLMGuardPromptInjectionBackend(threshold=threshold)

    # Auto mode: prefer llm_guard or huggingface if installed, else heuristic fallback.
    try:
        import llm_guard  # type: ignore[import-untyped]  # noqa: F401

        return LLMGuardPromptInjectionBackend(threshold=threshold)
    except ImportError:
        pass

    try:
        import transformers  # type: ignore[import-untyped]  # noqa: F401

        return HuggingFacePromptGuardBackend(
            model_name=hf_model_name,
            local_files_only=hf_local_files_only,
        )
    except ImportError:
        logger.warning(
            "Neither llm-guard nor transformers is installed; using heuristic fallback backend."
        )
        return HeuristicInjectionBackend()


class InjectionGuard:
    """Scores user prompts and retrieved RAG contexts for prompt injection/jailbreak risk."""

    def __init__(
        self,
        *,
        risk_threshold: float = 0.85,
        backend: Literal["auto", "huggingface", "llm_guard", "heuristic"] = "auto",
        hf_model_name: str = "meta-llama/Llama-Prompt-Guard-2-86M",
        hf_local_files_only: bool = False,
        classifier: InjectionClassifierBackend | None = None,
    ) -> None:
        if not 0.0 <= risk_threshold <= 1.0:
            raise ValueError("risk_threshold must be between 0.0 and 1.0")
        self.risk_threshold = risk_threshold
        self.classifier: InjectionClassifierBackend = classifier or _build_backend(
            backend,
            hf_model_name=hf_model_name,
            hf_local_files_only=hf_local_files_only,
            threshold=risk_threshold,
        )

    def _score_sync(self, text: str) -> tuple[float, str]:
        try:
            return self.classifier.score(text)
        except Exception as exc:
            # Fail safely to heuristic if a local HF/llm-guard model download fails at runtime.
            if self.classifier.backend_name != "heuristic":
                logger.warning(
                    "Classifier backend '%s' failed (%s); falling back to heuristic scorer.",
                    self.classifier.backend_name,
                    exc,
                )
                return HeuristicInjectionBackend().score(text)
            raise

    async def evaluate(
        self,
        user_prompts: Sequence[str],
        rag_contexts: Sequence[str] | None = None,
    ) -> InjectionGuardResult:
        """Score user prompts and RAG chunks asynchronously and log evaluation latency."""
        start = time.perf_counter()

        segments: list[tuple[Literal["user_prompt", "rag_context"], int, str]] = []
        for idx, prompt in enumerate(user_prompts):
            if prompt and prompt.strip():
                segments.append(("user_prompt", idx, prompt))
        for idx, ctx in enumerate(rag_contexts or ()):
            if ctx and ctx.strip():
                segments.append(("rag_context", idx, ctx))

        findings: list[ScoredSegment] = []
        for source, idx, text in segments:
            score, label = await asyncio.to_thread(self._score_sync, text)
            findings.append(
                ScoredSegment(
                    source=source,
                    index=idx,
                    risk_score=score,
                    label=label,
                    preview=text[:80].replace("\n", " "),
                )
            )

        max_score = max((item.risk_score for item in findings), default=0.0)
        blocked_sources = [
            f"{item.source}[{item.index}]"
            for item in findings
            if item.risk_score >= self.risk_threshold
        ]
        blocked = len(blocked_sources) > 0
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        logger.info(
            "injection_guard.evaluated backend=%s segments=%d max_score=%.4f "
            "threshold=%.2f blocked=%s latency_ms=%.3f",
            self.classifier.backend_name,
            len(findings),
            max_score,
            self.risk_threshold,
            blocked,
            latency_ms,
        )

        return InjectionGuardResult(
            max_risk_score=max_score,
            threshold=self.risk_threshold,
            blocked=blocked,
            latency_ms=latency_ms,
            backend=self.classifier.backend_name,
            findings=findings,
            blocked_sources=blocked_sources,
        )
