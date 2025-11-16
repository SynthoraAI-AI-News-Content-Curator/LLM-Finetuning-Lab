"""Bias detection model."""

import logging
from typing import Dict, Any, Optional

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class BiasDetector:
    """
    Model for detecting bias in articles.

    Example:
        >>> detector = BiasDetector.from_pretrained("model-path")
        >>> analysis = detector.analyze_bias(article_text)
    """

    BIAS_CATEGORIES = [
        "political_left",
        "political_right",
        "neutral",
        "corporate",
        "sensationalist",
    ]

    def __init__(
        self,
        model,
        tokenizer,
        device: Optional[torch.device] = None,
    ):
        """Initialize bias detector."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Initialized BiasDetector on {self.device}")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        device: Optional[str] = None,
    ) -> "BiasDetector":
        """Load pretrained bias detector."""
        logger.info(f"Loading bias detector from {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)

        device_obj = torch.device(device) if device else None

        return cls(model, tokenizer, device=device_obj)

    def analyze_bias(
        self,
        text: str,
        return_details: bool = True,
    ) -> Dict[str, Any]:
        """
        Analyze text for potential bias.

        Args:
            text: Input text
            return_details: Return detailed analysis

        Returns:
            Bias analysis results
        """
        # Tokenize
        inputs = self.tokenizer(
            text,
            max_length=512,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)

        # Get bias scores
        bias_scores = {
            category: probs[0][i].item()
            for i, category in enumerate(self.BIAS_CATEGORIES)
            if i < probs.shape[1]
        }

        # Determine primary bias
        primary_bias = max(bias_scores, key=bias_scores.get)
        bias_score = bias_scores[primary_bias]

        result = {
            "primary_bias": primary_bias,
            "bias_score": bias_score,
            "is_neutral": primary_bias == "neutral",
        }

        if return_details:
            result["all_bias_scores"] = bias_scores

            # Additional analysis
            result["confidence_level"] = "high" if bias_score > 0.7 else "medium" if bias_score > 0.5 else "low"

        return result

    def save(self, output_dir: str):
        """Save model and tokenizer."""
        logger.info(f"Saving model to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
