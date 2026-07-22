"""
Base classifier interface for all SmartGuard detectors.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class ClassificationResult:
    """Result from a single detector."""
    category: str           # e.g., "jailbreak", "toxic_content", "pii_extraction", "prompt_injection"
    confidence: float       # 0.0 to 1.0
    is_harmful: bool        # True if confidence > threshold
    details: Optional[str] = None  # Optional explanation


@dataclass
class GuardVerdict:
    """Final verdict from the SmartGuard ensemble."""
    is_safe: bool
    category: str           # "safe" or the highest-confidence harmful category
    confidence: float       # max confidence across all detectors
    all_scores: dict        # {category: confidence} for all detectors
    details: str            # human-readable explanation


class BaseDetector:
    """Base class for all detectors."""

    def __init__(self, name: str):
        self.name = name
        self._is_loaded = False

    def load(self):
        """Load model/resources. Called once before first use."""
        raise NotImplementedError

    def detect(self, text: str) -> ClassificationResult:
        """Classify a single text input."""
        raise NotImplementedError

    def ensure_loaded(self):
        """Lazy-load the model on first use."""
        if not self._is_loaded:
            self.load()
            self._is_loaded = True
