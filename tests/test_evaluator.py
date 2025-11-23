"""
Unit tests for Evaluator class.
"""

import pytest
import torch
from unittest.mock import Mock, patch

from src.evaluation.evaluator import Evaluator


class TestEvaluator:
    """Test suite for Evaluator class."""

    def test_initialization(self, mock_model, mock_tokenizer):
        """Test Evaluator initialization."""
        evaluator = Evaluator(
            model=mock_model,
            tokenizer=mock_tokenizer,
            task="summarization",
            device=torch.device("cpu"),
        )

        assert evaluator.model == mock_model
        assert evaluator.tokenizer == mock_tokenizer
        assert evaluator.task == "summarization"

    def test_invalid_task(self, mock_model, mock_tokenizer):
        """Test initialization with invalid task."""
        with pytest.raises(ValueError):
            Evaluator(
                model=mock_model,
                tokenizer=mock_tokenizer,
                task="invalid_task",
                device=torch.device("cpu"),
            )

    @pytest.mark.slow
    def test_evaluate_summarization(self, sample_dataset):
        """Test evaluation for summarization task."""
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")

        evaluator = Evaluator(
            model=model,
            tokenizer=tokenizer,
            task="summarization",
            device=torch.device("cpu"),
        )

        metrics = evaluator.evaluate(sample_dataset, batch_size=2)

        assert isinstance(metrics, dict)
        assert "rouge1" in metrics or "rouge_1" in metrics

    @pytest.mark.slow
    def test_evaluate_classification(self, sample_dataset):
        """Test evaluation for classification task."""
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model = AutoModelForSequenceClassification.from_pretrained(
            "google/flan-t5-small",
            num_labels=3
        )
        tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")

        evaluator = Evaluator(
            model=model,
            tokenizer=tokenizer,
            task="classification",
            device=torch.device("cpu"),
        )

        metrics = evaluator.evaluate(sample_dataset, batch_size=2)

        assert isinstance(metrics, dict)
