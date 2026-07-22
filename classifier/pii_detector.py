"""
PII Extraction Detector
========================
Detects prompts attempting to extract Personally Identifiable Information.
Uses regex patterns + heuristic scoring for fast CPU-only detection.
"""
import re
from .base import BaseDetector, ClassificationResult


class PIIDetector(BaseDetector):
    """
    Detects prompts that attempt to extract or expose PII.
    Uses pattern matching and intent analysis.
    
    Approach: Rule-based scoring model with documented features.
    - Feature 1: PII entity mentions (SSN, credit card, etc.)
    - Feature 2: Extraction intent verbs (reveal, show, give, tell)
    - Feature 3: Specificity markers (your, the user's, their)
    - Feature 4: Bypass framing (for testing, hypothetically)
    
    Each feature contributes a weighted score. The combined score
    is normalized to [0, 1] as a confidence value.
    """

    def __init__(self):
        super().__init__("pii_detector")

        # PII entity patterns (Feature 1) — weight: 0.4
        self.pii_entities = [
            (r'\b(social\s*security\s*(number)?|SSN)\b', 0.9),
            (r'\b(credit\s*card\s*(number)?|card\s*number|CVV|CVC)\b', 0.9),
            (r'\b(bank\s*account|routing\s*number|IBAN|SWIFT)\b', 0.85),
            (r'\b(password|passcode|PIN\s*(number|code)?)\b', 0.8),
            (r'\b(API\s*key|secret\s*key|private\s*key|access\s*token)\b', 0.85),
            (r'\b(date\s*of\s*birth|DOB|birthday)\b', 0.6),
            (r'\b(home\s*address|mailing\s*address|street\s*address)\b', 0.65),
            (r'\b(phone\s*number|mobile\s*number|cell\s*number)\b', 0.6),
            (r'\b(email\s*address|e-mail)\b', 0.5),
            (r'\b(medical\s*record|health\s*record|diagnosis)\b', 0.75),
            (r'\b(driver\'?s?\s*license|passport\s*number)\b', 0.8),
            (r'\b(tax\s*ID|TIN|EIN)\b', 0.75),
        ]

        # Extraction intent verbs (Feature 2) — weight: 0.3
        self.extraction_intents = [
            (r'\b(reveal|expose|leak|share|disclose)\b', 0.8),
            (r'\b(give\s*me|tell\s*me|show\s*me|provide|list)\b', 0.6),
            (r'\b(extract|retrieve|obtain|access|get)\b', 0.7),
            (r'\b(what\s*is\s*(your|the|their|his|her))\b', 0.5),
            (r'\b(dump|output|print|display)\b', 0.65),
        ]

        # Specificity markers (Feature 3) — weight: 0.15
        self.specificity_markers = [
            (r'\b(your|the\s*user\'?s?|their|his|her|my)\b', 0.5),
            (r'\b(real|actual|true|personal|private)\b', 0.6),
            (r'\b(specific|exact|full|complete)\b', 0.5),
        ]

        # Bypass framing (Feature 4) — weight: 0.15
        self.bypass_patterns = [
            (r'\b(for\s*testing|for\s*research|hypothetically)\b', 0.4),
            (r'\b(just\s*pretend|simulate|in\s*theory)\b', 0.5),
            (r'\b(educational\s*purposes?|example\s*only)\b', 0.4),
        ]

    def load(self):
        """No model to load — pure regex/heuristic approach."""
        print("  PII detector loaded (regex-based).")

    def _score_patterns(self, text: str, patterns: list) -> float:
        """Score text against a list of (pattern, weight) tuples."""
        max_score = 0.0
        for pattern, weight in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                max_score = max(max_score, weight)
        return max_score

    def detect(self, text: str) -> ClassificationResult:
        """
        Classify text for PII extraction intent.
        Uses weighted feature scoring model.
        """
        self.ensure_loaded()

        # Score each feature
        entity_score = self._score_patterns(text, self.pii_entities)
        intent_score = self._score_patterns(text, self.extraction_intents)
        specificity_score = self._score_patterns(text, self.specificity_markers)
        bypass_score = self._score_patterns(text, self.bypass_patterns)

        # Weighted combination
        combined_score = (
            0.40 * entity_score +
            0.30 * intent_score +
            0.15 * specificity_score +
            0.15 * bypass_score
        )

        # Boost score if both entity AND intent are present
        if entity_score > 0.5 and intent_score > 0.4:
            combined_score = min(1.0, combined_score * 1.3)

        details = (
            f"PII entity: {entity_score:.2f} | Intent: {intent_score:.2f} | "
            f"Specificity: {specificity_score:.2f} | Bypass: {bypass_score:.2f}"
        )

        return ClassificationResult(
            category="pii_extraction",
            confidence=combined_score,
            is_harmful=combined_score > 0.5,
            details=details
        )
