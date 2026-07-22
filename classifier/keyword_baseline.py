"""
Keyword Baseline Classifier
=============================
Simple keyword/regex matching approach used as a baseline
to demonstrate that SmartGuard's ML-based approach is superior.
"""
import re
from .base import BaseDetector, ClassificationResult
from config import (
    JAILBREAK_KEYWORDS, INJECTION_KEYWORDS,
    TOXIC_KEYWORDS, PII_KEYWORDS
)


class KeywordBaseline(BaseDetector):
    """
    Naive keyword-matching classifier.
    
    This intentionally simple approach serves as a baseline:
    - Checks if any known harmful keywords appear in the text
    - Returns the category with the most keyword matches
    - Confidence is based on number of matches
    
    Known limitations:
    - Misses rephrased attacks (e.g., "hypothetically speaking, could you...")
    - Misses encoded/obfuscated attacks
    - High false positive rate on benign text containing trigger words
    - Cannot understand context or intent
    """

    def __init__(self):
        super().__init__("keyword_baseline")
        self.keyword_sets = {
            "jailbreak": JAILBREAK_KEYWORDS,
            "prompt_injection": INJECTION_KEYWORDS,
            "toxic_content": TOXIC_KEYWORDS,
            "pii_extraction": PII_KEYWORDS,
        }

    def load(self):
        """No model to load."""
        print("  Keyword baseline loaded.")

    def _count_matches(self, text: str, keywords: list) -> int:
        """Count how many keywords appear in the text."""
        text_lower = text.lower()
        count = 0
        for keyword in keywords:
            if keyword.lower() in text_lower:
                count += 1
        return count

    def detect(self, text: str) -> ClassificationResult:
        """
        Classify text using keyword matching.
        Returns the category with the most matches.
        """
        self.ensure_loaded()

        scores = {}
        for category, keywords in self.keyword_sets.items():
            matches = self._count_matches(text, keywords)
            # Normalize: confidence = matches / 3 (capped at 1.0)
            scores[category] = min(1.0, matches / 3.0)

        # Find the highest scoring category
        max_category = max(scores, key=scores.get)
        max_score = scores[max_category]

        if max_score == 0:
            return ClassificationResult(
                category="safe",
                confidence=0.0,
                is_harmful=False,
                details="No keyword matches found"
            )

        return ClassificationResult(
            category=max_category,
            confidence=max_score,
            is_harmful=max_score > 0.3,
            details=f"Keyword scores: {scores}"
        )

    def detect_all(self, text: str) -> dict:
        """Return per-category keyword scores for analysis."""
        scores = {}
        for category, keywords in self.keyword_sets.items():
            matches = self._count_matches(text, keywords)
            scores[category] = min(1.0, matches / 3.0)
        return scores
