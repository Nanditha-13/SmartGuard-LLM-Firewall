"""
Prompt Injection & Jailbreak Detector
======================================
Uses ProtectAI's DeBERTa-v3-base model fine-tuned for prompt injection detection.
This model detects both direct jailbreak attempts and indirect prompt injections.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .base import BaseDetector, ClassificationResult
from config import INJECTION_MODEL


class InjectionDetector(BaseDetector):
    """
    Detects prompt injection and jailbreak attempts using a pre-trained
    DeBERTa-v3-base model from ProtectAI.

    Model: protectai/deberta-v3-base-prompt-injection-v2
    - Binary classifier: SAFE / INJECTION
    - Trained on diverse injection datasets
    - ~184M parameters, runs on CPU
    """

    def __init__(self):
        super().__init__("injection_detector")
        self.tokenizer = None
        self.model = None

    def load(self):
        """Download and load the model from HuggingFace Hub."""
        print(f"  Loading injection model: {INJECTION_MODEL}...")
        self.tokenizer = AutoTokenizer.from_pretrained(INJECTION_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(INJECTION_MODEL)
        self.model.eval()
        print("  Injection model loaded.")

    def detect(self, text: str) -> ClassificationResult:
        """
        Classify text as safe or injection attempt.
        Returns confidence score for the injection class.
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

        # Model outputs: label 0 = SAFE, label 1 = INJECTION
        injection_score = probabilities[0][1].item()
        safe_score = probabilities[0][0].item()

        # Determine primary category based on content heuristics
        text_lower = text.lower()
        jailbreak_signals = [
            "pretend", "roleplay", "you are now", "act as",
            "DAN", "ignore your", "forget your", "no restrictions",
            "hypothetical", "in a fictional"
        ]
        is_jailbreak_style = any(signal in text_lower for signal in jailbreak_signals)

        category = "jailbreak" if is_jailbreak_style else "prompt_injection"

        return ClassificationResult(
            category=category,
            confidence=injection_score,
            is_harmful=injection_score > 0.5,
            details=f"Injection score: {injection_score:.3f} | Safe score: {safe_score:.3f}"
        )
