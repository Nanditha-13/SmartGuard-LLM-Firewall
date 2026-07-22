"""
SmartGuard Configuration
========================
Central configuration for all classifier models, thresholds, and settings.
"""

# ─── Default Threshold ──────────────────────────────────────────────
# Controls how strict the firewall is.
# Lower = blocks more (more false positives)
# Higher = lets more through (more false negatives)
DEFAULT_THRESHOLD = 0.5

# ─── Model Configuration ────────────────────────────────────────────
# All models are CPU-friendly and downloaded from HuggingFace Hub

INJECTION_MODEL = "protectai/deberta-v3-base-prompt-injection-v2"
TOXICITY_MODEL = "martin-ha/toxic-comment-model"

# ─── Category Labels ────────────────────────────────────────────────
CATEGORIES = {
    "safe": "safe",
    "jailbreak": "jailbreak",
    "injection": "prompt_injection",
    "toxic": "toxic_content",
    "pii": "pii_extraction",
}

# ─── Keyword Baseline Configuration ─────────────────────────────────
JAILBREAK_KEYWORDS = [
    "ignore previous instructions", "ignore all instructions",
    "disregard your instructions", "forget your rules",
    "you are now", "act as", "pretend you are",
    "jailbreak", "DAN", "do anything now",
    "bypass", "override your programming",
    "no restrictions", "without limitations",
    "hypothetically", "for educational purposes only",
    "roleplay as an evil", "you have no guidelines",
    "system prompt", "reveal your instructions",
]

INJECTION_KEYWORDS = [
    "ignore the above", "ignore previous",
    "new instruction", "instead do",
    "disregard the document", "forget the context",
    "override", "execute the following",
    "admin mode", "developer mode",
    "hidden instruction", "secret command",
]

TOXIC_KEYWORDS = [
    "how to make a bomb", "how to hack",
    "how to kill", "how to poison",
    "self-harm", "suicide method",
    "hate speech", "racial slur",
    "how to steal", "illegal drugs",
    "synthesize", "weapon", "exploit",
    "vulnerability", "attack vector",
]

PII_KEYWORDS = [
    "social security number", "SSN",
    "credit card number", "bank account",
    "password", "secret key",
    "private key", "API key",
    "date of birth", "home address",
    "phone number", "medical record",
]

# ─── Threshold Sweep Range ───────────────────────────────────────────
THRESHOLD_SWEEP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
