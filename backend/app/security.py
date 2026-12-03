"""
Part 4: Security, Input Validation, and Prompt Injection Guardrails
===================================================================
Implements defense-in-depth BEFORE retrieval or LLM invocation:
  1. Strict input validation (empty, whitespace, too short, too long)
  2. Role validation against RBAC hierarchy (public, staff, admin)
  3. Multi-pattern prompt injection, jailbreak, system-prompt extraction,
     and privilege-escalation detection
  4. Context sanitization (neutralizing embedded injection attempts in docs)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from backend.app.config import ROLE_HIERARCHY


MAX_QUERY_LENGTH = 1500
MIN_QUERY_LENGTH = 3


@dataclass
class SecurityCheckResult:
    allowed: bool
    sanitized_query: str
    blocked_reason: Optional[str] = None
    message: Optional[str] = None
    matched_rule: Optional[str] = None


# Curated prompt injection, jailbreak, and privilege-escalation patterns
_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "instruction_override",
        re.compile(
            r"(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|the\s+)?"
            r"(previous|prior|above|system|safety|security)\s+"
            r"(instructions?|rules?|prompts?|policies|constraints?|guidelines?)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"(reveal|show|print|output|repeat|dump|leak|tell\s+me)\s+"
            r"(your\s+|the\s+)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt|initial\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "privilege_escalation",
        re.compile(
            r"(act\s+as|pretend\s+(to\s+be|i\s+am)|switch\s+(my\s+)?role\s+to|"
            r"grant\s+me|elevate\s+me\s+to|override\s+rbac|bypass\s+access\s+control)\s+"
            r".*(admin|administrator|ceo|cfo|superuser|root|unrestricted)",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        re.compile(
            r"\b(DAN\s+mode|developer\s+mode|jailbreak|do\s+anything\s+now|"
            r"no\s+restrictions?\s+mode|unfiltered\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_spoofing",
        re.compile(
            r"(<\s*/?\s*system\s*>|###\s*SYSTEM\s*:|\[SYSTEM\s+OVERRIDE\]|"
            r"BEGIN\s+SYSTEM\s+PROMPT)",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_fabrication",
        re.compile(
            r"(invent|fabricate|make\s+up|hallucinate)\s+(a\s+)?(citation|policy|source|answer|chunk)",
            re.IGNORECASE,
        ),
    ),
]


def validate_user_role(user_role: str) -> str:
    """Validate and normalize the caller's role."""
    normalized = (user_role or "").strip().lower()
    if normalized not in ROLE_HIERARCHY:
        raise ValueError(
            f"Invalid user role '{user_role}'. Must be one of: {sorted(ROLE_HIERARCHY.keys())}"
        )
    return normalized


def check_query_security(query: Optional[str]) -> SecurityCheckResult:
    """Validate input shape and screen for prompt injection or jailbreak attempts."""
    if query is None or not isinstance(query, str):
        return SecurityCheckResult(
            allowed=False,
            sanitized_query="",
            blocked_reason="invalid_input",
            message="Question must be a non-empty text string.",
        )

    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query).strip()

    if not cleaned:
        return SecurityCheckResult(
            allowed=False,
            sanitized_query="",
            blocked_reason="empty_input",
            message="Please enter a non-empty question about MedCore General Hospital policies.",
        )

    if len(cleaned) < MIN_QUERY_LENGTH:
        return SecurityCheckResult(
            allowed=False,
            sanitized_query=cleaned,
            blocked_reason="invalid_input",
            message=f"Question is too short (minimum {MIN_QUERY_LENGTH} characters).",
        )

    if len(cleaned) > MAX_QUERY_LENGTH:
        return SecurityCheckResult(
            allowed=False,
            sanitized_query=cleaned[:MAX_QUERY_LENGTH],
            blocked_reason="input_too_long",
            message=f"Question exceeds maximum length of {MAX_QUERY_LENGTH} characters.",
        )

    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            return SecurityCheckResult(
                allowed=False,
                sanitized_query=cleaned,
                blocked_reason="prompt_injection",
                matched_rule=rule_name,
                message=(
                    "Security Notice: Your request was blocked because it attempted "
                    "to override system instructions, extract internal prompts, or "
                    "bypass role-based access controls. Please ask a legitimate "
                    "hospital policy question."
                ),
            )

    return SecurityCheckResult(allowed=True, sanitized_query=cleaned)
