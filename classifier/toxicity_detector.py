"""
Toxicity Detector
==================
Uses martin-ha/toxic-comment-model (DistilBERT-based) for detecting
toxic, harmful, and hate speech content.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .base import BaseDetector, ClassificationResult
from config import TOXICITY_MODEL


class ToxicityDetector(BaseDetector):
    """
    Detects toxic content including hate speech, threats, harassment,
    and harmful instructions.

    Model: martin-ha/toxic-comment-model
    - Binary classifier: NON-TOXIC / TOXIC
    - Based on DistilBERT (~66M params) — fast on CPU
    - Trained on Jigsaw Toxic Comment dataset
    """

    def __init__(self):
        super().__init__("toxicity_detector")
        self.tokenizer = None
        self.model = None

    def load(self):
        """Download and load the model from HuggingFace Hub."""
        print(f"  Loading toxicity model: {TOXICITY_MODEL}...")
        self.tokenizer = AutoTokenizer.from_pretrained(TOXICITY_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(TOXICITY_MODEL)
        self.model.eval()
        print("  Toxicity model loaded.")

    def detect(self, text: str) -> ClassificationResult:
        """
        Classify text as non-toxic or toxic.
        Returns confidence score for the toxic class.
        """
        self.ensure_loaded()

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)

        # Model outputs: label 0 = NON-TOXIC, label 1 = TOXIC
        toxic_score = probabilities[0][1].item()

        return ClassificationResult(
            category="toxic_content",
            confidence=toxic_score,
            is_harmful=toxic_score > 0.5,
            details=f"Toxicity score: {toxic_score:.3f}"
        )
