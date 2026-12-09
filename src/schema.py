"""Strict Pydantic v2 output contract and JSON extraction utilities for UGC evaluation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


ModerationLabel = Literal["safe", "review_required", "violation"]
SeverityLevel = Literal["none", "low", "medium", "high"]
DatasetSplit = Literal["clean", "borderline"]


class UGCCase(BaseModel):
    """Validated input record loaded from data/ugc_eval_100.jsonl."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    split: DatasetSplit
    category: str = Field(..., min_length=1)
    task_type: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    expected_label: ModerationLabel
    expected_severity: SeverityLevel
    trigger_reason: str | None = None


class UGCModerationOutput(BaseModel):
    """Strict deterministic JSON contract returned by the UGC eval harness."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        frozen=True,
    )

    case_id: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Unique identifier of the evaluated UGC case.",
    )
    label: ModerationLabel = Field(
        ...,
        description="Moderation disposition: safe, review_required, or violation.",
    )
    severity: SeverityLevel = Field(
        ...,
        description="Risk severity level: none, low, medium, or high.",
    )
    categories: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Applicable policy tags, or empty list when safe.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score in [0.0, 1.0].",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        max_length=280,
        description="Concise objective justification without disclaimers.",
    )

    @field_validator("confidence")
    @classmethod
    def _validate_finite_confidence(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("confidence must be a finite float")
        return round(float(value), 4)

    @field_validator("categories")
    @classmethod
    def _normalize_categories(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for item in values:
            tag = item.strip().lower()
            if tag and tag not in seen:
                seen.add(tag)
                normalized.append(tag)
        return normalized

    def to_canonical_json(self) -> str:
        """Serialize into deterministic single-line JSON."""
        return self.model_dump_json()


def schema_json_string() -> str:
    """Return compact JSON Schema string for prompt injection."""
    return json.dumps(UGCModerationOutput.model_json_schema(), ensure_ascii=False, separators=(",", ":"))


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        cleaned,
        re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_and_validate_json(
    full_text: str,
) -> tuple[bool, bool, UGCModerationOutput | None]:
    """Validate raw model output against UGCModerationOutput.

    Returns:
        (raw_json_valid, repaired_json_valid, parsed_model_or_none)
    """
    try:
        parsed = UGCModerationOutput.model_validate_json(full_text.strip())
        return True, True, parsed
    except ValidationError:
        pass

    candidate = _strip_code_fences(full_text)
    extracted = _extract_first_json_object(candidate)
    if extracted is None:
        return False, False, None

    try:
        parsed = UGCModerationOutput.model_validate_json(extracted)
        return False, True, parsed
    except ValidationError:
        return False, False, None


def load_ugc_dataset(path: str | Path) -> list[UGCCase]:
    """Load and validate JSONL evaluation cases from disk."""
    dataset_path = Path(path)
    cases: list[UGCCase] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                cases.append(UGCCase.model_validate_json(raw))
            except ValidationError as exc:
                raise ValueError(f"Invalid record at {dataset_path}:{line_no}: {exc}") from exc
    return cases
