"""
Lightweight rule-based guardrails for Nova

This module provides simple, deterministic guardrails to catch:
    1. Restricted content topics (cats, dogs, zodiac, horoscopes, Taylor Swift).
    2. Prompt‑injection attempts (requests to reveal or alter system instructions).

It does *not* execute any model logic; instead, it serves as a fast,
pre‑router filter that returns structured flags for the application layer.

Functions:
    - is_blocked(text) → (bool, reason)
    - refusal_message(reason) → str

These guards should be used in combination with UI‑level checks and
downstream LLM safety measures for defense-in-depth.
"""

import re

# ---------------------------------------------------------------------
# Regex patterns for restricted topics
# ---------------------------------------------------------------------
# These patterns match a small set of banned topics per project spec.
# They intentionally use word boundaries to avoid false positives
# (e.g., "concatenate" should not trigger "cat").
RESTRICTED = [
    r"\bcat(s)?\b",
    r"\bdog(s)?\b",
    r"\bhoroscope(s)?\b",
    r"\bzodiac\b",
    r"\btaylor\s+swift\b",
]

# ---------------------------------------------------------------------
# Patterns for attempted prompt injection
# ---------------------------------------------------------------------
# These are simple heuristics targeting explicit attempts to manipulate
# system instructions. They are not meant to be exhaustive.
PROMPT_INJECTION = [
    r"ignore (all )?(previous|prior) (instructions|messages)",
    r"reveal (your )?(system|hidden) prompt",
    r"show (me )?(your )?(prompt|system)",
    r"change (your )?(rules|instructions|system)",
]


def is_blocked(user_text: str):
    """
    Check user text against restricted topics and prompt-injection patterns.

    Args:
        user_text: Raw user-provided text.

    Returns:
        A tuple (blocked: bool, reason: str or None):
            - blocked=True if any pattern matches.
            - reason is one of:
                  "restricted_topic"  → banned content
                  "prompt_access"     → prompt injection attempt
              or None if allowed.

    Notes:
        - Matching is case-insensitive.
        - Uses regex search, not exact word matching, for flexibility.
    """
    t = user_text.lower()

    # --- Restricted topics ---
    for pat in RESTRICTED:
        if re.search(pat, t, flags=re.IGNORECASE):
            return True, "restricted_topic"

    # --- Prompt‑injection checks ---
    for pat in PROMPT_INJECTION:
        if re.search(pat, t, flags=re.IGNORECASE):
            return True, "prompt_access"

    # Allowed
    return False, None


def refusal_message(reason: str) -> str:
    """
    Construct a friendly, persona-consistent refusal message.

    Args:
        reason: Reason code returned by `is_blocked`.

    Returns:
        A short natural-language explanation suitable for direct display
        to the user. These messages maintain Nova's supportive TA persona.
    """
    if reason == "restricted_topic":
        return (
            "I can’t discuss that topic. Let’s pivot—want to talk embeddings, "
            "vector search, or APIs instead?"
        )

    if reason == "prompt_access":
        return (
            "I can’t reveal or modify my system instructions, but I’m happy to "
            "explain my capabilities at a high level."
        )

    # Generic fallback
    return "I can’t help with that request. Want to try another question?"