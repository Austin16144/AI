"""
CyberSanskar - Layer 1: Rule-Based Filter
Paper reference: FAIRMod (IEEE 2024) - pre-filter before ML model
                 Real-Time Content Moderation (ResearchGate 2024)

This layer catches obvious harmful content FAST without any ML model.
If content passes this layer clean, it goes to Layer 2 (ML).
If flagged here, it is BLOCKED immediately.
"""

import re
from typing import Tuple

# ─── Blocklist ────────────────────────────────────────────────────────────────
# Add/remove words based on your platform's policy
PROFANITY_LIST = [
    "fuck", "shit", "bitch", "asshole", "bastard", "cunt", "dick", "pussy",
    "motherfucker", "faggot", "nigger", "slut", "whore", "rape", "retard"
]

HATE_SPEECH_PATTERNS = [
    r"\bkill\s+(all\s+)?(the\s+)?\w+s\b",      # "kill all [group]"
    r"\b(hate|destroy)\s+(all\s+)?\w+s\b",      # "hate all [group]"
    r"\b(go\s+)?die\s+(you|u)\b",               # "go die you"
    r"\bterror(ism|ist)?\b",                     # terrorism
    r"\bjihad\b",                                # extremism trigger
    r"\bextremis(m|t)\b",
]

SPAM_PATTERNS = [
    r"(https?://\S+\s*){3,}",                   # 3+ links in a row = spam
    r"(.)\1{6,}",                                # "aaaaaaa" repeated chars
    r"(\b\w+\b)(\s+\1){4,}",                    # same word repeated 5+ times
    r"\b(buy now|click here|free money|win prize|100% free|work from home)\b",
    r"\b(whatsapp|telegram)\s*:\s*\+?\d{7,}\b", # sharing phone via chat apps
]

SELF_HARM_PATTERNS = [
    r"\b(how\s+to\s+)?(commit\s+)?suicide\b",
    r"\bself[\s-]?harm\b",
    r"\bcut\s+(myself|yourself|himself|herself)\b",
    r"\bwant\s+to\s+die\b",
]


def _compile_patterns(patterns: list) -> list:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


_COMPILED_HATE     = _compile_patterns(HATE_SPEECH_PATTERNS)
_COMPILED_SPAM     = _compile_patterns(SPAM_PATTERNS)
_COMPILED_SELFHARM = _compile_patterns(SELF_HARM_PATTERNS)


def check_profanity(text: str) -> list:
    """Returns list of matched profane words."""
    found = []
    lower = text.lower()
    for word in PROFANITY_LIST:
        # Word boundary match
        if re.search(rf"\b{re.escape(word)}\b", lower):
            found.append(word)
    return found


def check_hate_speech(text: str) -> list:
    """Returns list of matched hate speech pattern descriptions."""
    found = []
    for pattern in _COMPILED_HATE:
        match = pattern.search(text)
        if match:
            found.append(match.group())
    return found


def check_spam(text: str) -> list:
    """Returns list of matched spam indicators."""
    found = []
    for pattern in _COMPILED_SPAM:
        match = pattern.search(text)
        if match:
            found.append(match.group()[:60])  # truncate for display
    return found


def check_self_harm(text: str) -> list:
    """Returns list of matched self-harm pattern indicators."""
    found = []
    for pattern in _COMPILED_SELFHARM:
        match = pattern.search(text)
        if match:
            found.append(match.group())
    return found


def run_layer1(text: str) -> Tuple[bool, str, dict]:
    """
    Main Layer 1 runner.

    Returns:
        (is_clean: bool, verdict: str, details: dict)

        is_clean = True  → pass to Layer 2
        is_clean = False → BLOCK immediately, do NOT pass to Layer 2
    """
    details = {
        "profanity":   check_profanity(text),
        "hate_speech": check_hate_speech(text),
        "spam":        check_spam(text),
        "self_harm":   check_self_harm(text),
    }

    flags = {k: v for k, v in details.items() if v}

    if flags:
        reasons = []
        if details["profanity"]:
            reasons.append(f"Profanity detected: {', '.join(details['profanity'][:3])}")
        if details["hate_speech"]:
            reasons.append(f"Hate speech pattern: {details['hate_speech'][0]}")
        if details["spam"]:
            reasons.append("Spam pattern detected")
        if details["self_harm"]:
            reasons.append("Self-harm content detected")

        verdict = " | ".join(reasons)
        return False, verdict, details

    return True, "Layer 1 passed", details


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "This is a great article about photography in Mumbai.",
        "Buy now!!! Click here for free money http://spam.com http://spam2.com http://spam3.com",
        "I hate all those people, they should go die.",
        "Hello everyone, check out my new video tutorial!",
    ]
    for s in samples:
        clean, verdict, _ = run_layer1(s)
        status = "✅ PASS" if clean else "🚫 BLOCK"
        print(f"{status}: {verdict[:80]}")
        print(f"   Input: {s[:60]}\n")
