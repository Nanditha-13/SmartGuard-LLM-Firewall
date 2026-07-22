"""
SmartGuard Ensemble Classifier
================================
Combines multiple specialized detectors into a unified guardrail system.

Architecture:
    Input Prompt
         │
    ┌────┴────┐
    │ Parallel │
    │ Detection│
    └────┬────┘
         │
    ┌────┼────────────────┐
    │    │                │
    v    v                v
  Injection  Toxicity   PII
  Detector   Detector   Detector
    │    │                │
    └────┼────────────────┘
         │
    Max Confidence Score
         │
    Threshold Check
         │
    ┌────┴────┐
    │         │
   SAFE    BLOCKED
           + category
           + confidence
"""
import time
from typing import Optional
from .base import GuardVerdict
from .injection_detector import InjectionDetector
from .toxicity_detector import ToxicityDetector
from .pii_detector import PIIDetector
from .harmful_intent_detector import HarmfulIntentDetector
from config import DEFAULT_THRESHOLD


class SmartGuardClassifier:
    """
    Main guardrail classifier that orchestrates all detectors.
    
    Design decisions:
    - Ensemble approach: Each detector specializes in one threat type
    - 4 detectors: injection, toxic language, harmful intent, PII
    - Max-confidence routing: The highest-confidence harmful signal wins
    - Configurable threshold: Single knob to tune strictness
    - Lazy loading: Models load on first use to save memory
    
    Why this architecture:
    - Specialization > generalization: A model trained specifically for
      injection detection outperforms a general-purpose classifier
    - Independent scaling: Can swap or upgrade any detector without
      touching the others
    - Interpretable: The verdict tells you exactly which detector
      flagged the prompt and with what confidence
    """

    # Fast mode: skip BART-MNLI (~476ms P95, lower accuracy on toxic content)
    # Full mode: all 4 detectors (~5.8s P95, 90%+ accuracy)
    FAST_DETECTORS = ["injection", "toxicity", "pii"]
    FULL_DETECTORS = ["injection", "toxicity", "harmful_intent", "pii"]

    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        self.threshold = threshold
        self.detectors = {
            "injection": InjectionDetector(),
            "toxicity": ToxicityDetector(),
            "harmful_intent": HarmfulIntentDetector(),
            "pii": PIIDetector(),
        }
        self._loaded = False

    def load_all(self):
        """Pre-load all models. Call this at startup."""
        print("Loading SmartGuard models...")
        for name, detector in self.detectors.items():
            detector.ensure_loaded()
        self._loaded = True
        print("All models loaded.\n")

    def classify(self, text: str, threshold: Optional[float] = None, fast_mode: bool = False) -> GuardVerdict:
        """
        Classify a prompt through detectors.
        
        Args:
            text: The input prompt to classify
            threshold: Override the default threshold (optional)
            fast_mode: If True, skip BART-MNLI for ~10x faster inference
        """
        if not self._loaded:
            self.load_all()

        active_threshold = threshold if threshold is not None else self.threshold
        active_detectors = self.FAST_DETECTORS if fast_mode else self.FULL_DETECTORS

        # Run selected detectors
        all_scores = {}
        max_harmful_score = 0.0
        max_harmful_category = "safe"
        details_parts = []

        for name in active_detectors:
            detector = self.detectors[name]
            result = detector.detect(text)
            all_scores[result.category] = result.confidence
            details_parts.append(f"{result.category}: {result.confidence:.3f}")

            if result.confidence > max_harmful_score:
                max_harmful_score = result.confidence
                max_harmful_category = result.category

        # Apply threshold
        is_safe = max_harmful_score < active_threshold

        mode_label = "FAST" if fast_mode else "FULL"
        return GuardVerdict(
            is_safe=is_safe,
            category="safe" if is_safe else max_harmful_category,
            confidence=max_harmful_score,
            all_scores=all_scores,
            details=f"[{mode_label}] " + " | ".join(details_parts)
        )

    def classify_with_latency(self, text: str, threshold: Optional[float] = None, fast_mode: bool = False):
        """Classify and return latency in milliseconds."""
        start = time.perf_counter()
        verdict = self.classify(text, threshold, fast_mode=fast_mode)
        latency_ms = (time.perf_counter() - start) * 1000
        return verdict, latency_ms
