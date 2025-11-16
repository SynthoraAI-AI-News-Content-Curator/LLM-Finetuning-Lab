"""Summarization model wrapper."""

import logging
from typing import Optional, List, Dict, Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger(__name__)


class SummarizationModel:
    """
    Wrapper for summarization models optimized for SynthoraAI.

    Example:
        >>> model = SummarizationModel.from_pretrained(
        ...     "google/flan-t5-base"
        ... )
        >>> summary = model.summarize(article_text)
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize summarization model.

        Args:
            model: Transformer model
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Initialized SummarizationModel on {self.device}")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        device: Optional[str] = None,
    ) -> "SummarizationModel":
        """Load pretrained model."""
        logger.info(f"Loading model from {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        device_obj = torch.device(device) if device else None

        return cls(model, tokenizer, device=device_obj)

    def summarize(
        self,
        text: str,
        max_length: int = 200,
        min_length: int = 50,
        num_beams: int = 4,
        temperature: float = 1.0,
        top_p: float = 0.9,
        length_penalty: float = 1.0,
    ) -> str:
        """
        Generate summary for text.

        Args:
            text: Input text
            max_length: Maximum summary length
            min_length: Minimum summary length
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            length_penalty: Length penalty

        Returns:
            Generated summary
        """
        # Prepare input
        inputs = self.tokenizer(
            text,
            max_length=1024,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                temperature=temperature,
                top_p=top_p,
                length_penalty=length_penalty,
                early_stopping=True,
            )

        # Decode
        summary = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return summary

    def batch_summarize(
        self,
        texts: List[str],
        batch_size: int = 8,
        **kwargs,
    ) -> List[str]:
        """
        Summarize multiple texts in batches.

        Args:
            texts: List of input texts
            batch_size: Batch size
            **kwargs: Additional arguments for summarize()

        Returns:
            List of summaries
        """
        summaries = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            # Tokenize batch
            inputs = self.tokenizer(
                batch,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=kwargs.get("max_length", 200),
                    min_length=kwargs.get("min_length", 50),
                    num_beams=kwargs.get("num_beams", 4),
                    early_stopping=True,
                )

            # Decode
            batch_summaries = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
            )
            summaries.extend(batch_summaries)

        return summaries

    def save(self, output_dir: str):
        """Save model and tokenizer."""
        logger.info(f"Saving model to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

    def to_synthoraai_format(self) -> Dict[str, Any]:
        """
        Export model configuration for SynthoraAI integration.

        Returns:
            Configuration dictionary
        """
        return {
            "model_type": "summarization",
            "architecture": self.model.config.model_type,
            "max_input_length": 1024,
            "max_output_length": 200,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "supports_batch": True,
        }
