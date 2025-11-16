"""Model evaluation implementation."""

import logging
from typing import Dict, Any, Optional, List

import torch
from datasets import Dataset
from tqdm import tqdm

from .metrics import compute_rouge, compute_bleu, compute_bertscore

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Model evaluation class.

    Example:
        >>> evaluator = Evaluator(
        ...     model=model,
        ...     tokenizer=tokenizer,
        ...     task="summarization"
        ... )
        >>> results = evaluator.evaluate(test_dataset)
    """

    def __init__(
        self,
        model,
        tokenizer,
        task: str = "summarization",
        device: Optional[torch.device] = None,
    ):
        """
        Initialize evaluator.

        Args:
            model: Model to evaluate
            tokenizer: Tokenizer
            task: Task type
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.task = task
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.model.eval()

        logger.info(f"Initialized evaluator for task: {task}")

    def generate_predictions(
        self,
        dataset: Dataset,
        batch_size: int = 8,
        max_length: int = 200,
    ) -> List[str]:
        """
        Generate predictions for dataset.

        Args:
            dataset: Input dataset
            batch_size: Batch size
            max_length: Maximum generation length

        Returns:
            List of generated predictions
        """
        predictions = []

        logger.info(f"Generating predictions for {len(dataset)} examples")

        for i in tqdm(range(0, len(dataset), batch_size)):
            batch = dataset[i:i + batch_size]
            texts = batch["content"]

            # Tokenize
            inputs = self.tokenizer(
                texts,
                max_length=1024,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    num_beams=4,
                    early_stopping=True,
                )

            # Decode
            batch_predictions = self.tokenizer.batch_decode(
                outputs,
                skip_special_tokens=True,
            )
            predictions.extend(batch_predictions)

        return predictions

    def evaluate(
        self,
        dataset: Dataset,
        batch_size: int = 8,
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model on dataset.

        Args:
            dataset: Evaluation dataset
            batch_size: Batch size
            metrics: List of metrics to compute (default: ["rouge", "bleu"])

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = metrics or ["rouge", "bleu"]

        logger.info(f"Evaluating model with metrics: {metrics}")

        # Generate predictions
        predictions = self.generate_predictions(dataset, batch_size=batch_size)

        # Get references
        if self.task == "summarization":
            references = dataset["summary"]
        else:
            references = dataset["label"]

        # Compute metrics
        results = {}

        if "rouge" in metrics:
            rouge_scores = compute_rouge(predictions, references)
            results.update(rouge_scores)

        if "bleu" in metrics:
            bleu_score = compute_bleu(predictions, references)
            results["bleu"] = bleu_score

        if "bertscore" in metrics:
            bertscore = compute_bertscore(predictions, references)
            results.update(bertscore)

        logger.info("Evaluation results:")
        for metric, value in results.items():
            logger.info(f"  {metric}: {value:.4f}")

        return results

    def evaluate_single(
        self,
        text: str,
        reference: Optional[str] = None,
        max_length: int = 200,
    ) -> Dict[str, Any]:
        """
        Evaluate on a single example.

        Args:
            text: Input text
            reference: Reference output (optional)
            max_length: Maximum generation length

        Returns:
            Dictionary with prediction and metrics
        """
        # Tokenize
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
                num_beams=4,
                early_stopping=True,
            )

        # Decode
        prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        result = {"prediction": prediction}

        # Compute metrics if reference is provided
        if reference:
            rouge_scores = compute_rouge([prediction], [reference])
            result["metrics"] = rouge_scores

        return result
