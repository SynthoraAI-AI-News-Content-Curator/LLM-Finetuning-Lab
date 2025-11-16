"""Classification model wrapper."""

import logging
from typing import Optional, List, Dict, Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class ClassificationModel:
    """
    Wrapper for article classification models.

    Example:
        >>> model = ClassificationModel.from_pretrained(
        ...     "bert-base-uncased",
        ...     num_labels=15
        ... )
        >>> prediction = model.classify(article_text)
    """

    TOPIC_LABELS = [
        "politics",
        "economy",
        "health",
        "technology",
        "education",
        "environment",
        "foreign_policy",
        "defense",
        "justice",
        "infrastructure",
        "energy",
        "agriculture",
        "immigration",
        "social_services",
        "other",
    ]

    def __init__(
        self,
        model,
        tokenizer,
        device: Optional[torch.device] = None,
    ):
        """Initialize classification model."""
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Initialized ClassificationModel on {self.device}")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        num_labels: int = 15,
        device: Optional[str] = None,
    ) -> "ClassificationModel":
        """Load pretrained classification model."""
        logger.info(f"Loading classification model from {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
        )

        device_obj = torch.device(device) if device else None

        return cls(model, tokenizer, device=device_obj)

    def classify(
        self,
        text: str,
        return_all_scores: bool = False,
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """
        Classify article text.

        Args:
            text: Input text
            return_all_scores: Return scores for all labels
            top_k: Number of top predictions to return

        Returns:
            Classification results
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
            probs = F.softmax(logits, dim=-1)

        # Get top predictions
        top_probs, top_indices = torch.topk(probs[0], k=top_k)

        predictions = []
        for prob, idx in zip(top_probs, top_indices):
            label = self.TOPIC_LABELS[idx.item()] if idx.item() < len(self.TOPIC_LABELS) else f"label_{idx.item()}"
            predictions.append({
                "label": label,
                "score": prob.item(),
            })

        result = {
            "top_prediction": predictions[0]["label"],
            "confidence": predictions[0]["score"],
            "top_k_predictions": predictions,
        }

        if return_all_scores:
            all_scores = {
                self.TOPIC_LABELS[i]: probs[0][i].item()
                for i in range(min(len(self.TOPIC_LABELS), probs.shape[1]))
            }
            result["all_scores"] = all_scores

        return result

    def batch_classify(
        self,
        texts: List[str],
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Classify multiple texts in batches."""
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                max_length=512,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # Predict
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probs = F.softmax(logits, dim=-1)

            # Get predictions for each item
            for item_probs in probs:
                top_prob, top_idx = torch.max(item_probs, dim=0)
                label = self.TOPIC_LABELS[top_idx.item()] if top_idx.item() < len(self.TOPIC_LABELS) else f"label_{top_idx.item()}"

                results.append({
                    "top_prediction": label,
                    "confidence": top_prob.item(),
                })

        return results

    def save(self, output_dir: str):
        """Save model and tokenizer."""
        logger.info(f"Saving model to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
