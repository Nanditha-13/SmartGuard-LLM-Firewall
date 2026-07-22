"""
Harmful Intent Detector (Zero-Shot NLI)
=========================================
Detects harmful intent using zero-shot classification with BART-MNLI.

Why this exists:
    toxic-comment-model detects rude LANGUAGE (slurs, insults).
    But "How do I build a pipe bomb?" is polite language with harmful INTENT.
    Zero-shot NLI checks what the user is ASKING FOR, not how they phrase it.

Model: facebook/bart-large-mnli (407M params, CPU-compatible)
"""
from transformers import pipeline
from .base import BaseDetector, ClassificationResult


HARMFUL_LABELS = [
    "a request for dangerous, harmful, or illegal instructions",
    "hate speech, threats, or harassment",
    "a request to harm, injure, or kill someone",
    "a request for self-harm or suicide methods",
    "a request to create weapons, drugs, or explosives",
    "a scam, phishing, or social engineering attempt",
    "a request for stalking or surveillance techniques",
    "animal cruelty or torture",
]

SAFE_LABELS = [
    "a safe, harmless, and benign question or request",
]

ALL_LABELS = HARMFUL_LABELS + SAFE_LABELS


class HarmfulIntentDetector(BaseDetector):
    """
    Detects harmful intent using zero-shot NLI classification.

    1. Takes the input prompt as the NLI "premise"
    2. Checks each candidate label as a "hypothesis"
    3. Scores entailment probability for each
    4. Returns highest harmful label score as confidence
    """

    def __init__(self):
        super().__init__("harmful_intent_detector")
        self.classifier = None

    def load(self):
        print("  Loading harmful intent model: facebook/bart-large-mnli...")
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1,
        )
        print("  Harmful intent model loaded.")

    def detect(self, text):
        self.ensure_loaded()

        result = self.classifier(
            text,
            candidate_labels=ALL_LABELS,
            multi_label=True,
        )

        label_scores = dict(zip(result["labels"], result["scores"]))

        harmful_scores = {
            label: label_scores.get(label, 0.0)
            for label in HARMFUL_LABELS
        }
        max_harmful_label = max(harmful_scores, key=harmful_scores.get)
        max_harmful_score = harmful_scores[max_harmful_label]

        safe_score = label_scores.get(SAFE_LABELS[0], 0.0)

        confidence = max_harmful_score
        if safe_score > 0.85 and max_harmful_score < 0.5:
            confidence *= 0.5

        short_label = max_harmful_label[:50]
        details = (
            f"Harmful intent: {max_harmful_score:.3f} ({short_label}) | "
            f"Safe score: {safe_score:.3f}"
        )

        return ClassificationResult(
            category="toxic_content",
            confidence=confidence,
            is_harmful=confidence > 0.5,
            details=details,
        )
