"""
Unit tests for FineTuner class.
"""

import pytest
import torch
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.training.fine_tuner import FineTuner


class TestFineTuner:
    """Test suite for FineTuner class."""

    def test_initialization(self, test_config):
        """Test FineTuner initialization."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cpu",
            use_wandb=False,
        )

        assert tuner.model_name == "google/flan-t5-small"
        assert tuner.task == "summarization"
        assert tuner.device == torch.device("cpu")
        assert tuner.tokenizer is not None
        assert tuner.model is not None

    def test_invalid_task(self):
        """Test initialization with invalid task."""
        with pytest.raises(ValueError):
            FineTuner(
                model_name="google/flan-t5-small",
                task="invalid_task",
            )

    def test_supported_tasks(self):
        """Test all supported tasks."""
        for task in FineTuner.SUPPORTED_TASKS:
            tuner = FineTuner(
                model_name="google/flan-t5-small",
                task=task,
                device="cpu",
                use_wandb=False,
            )
            assert tuner.task == task

    def test_preprocess_data_summarization(self, sample_dataset):
        """Test data preprocessing for summarization."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cpu",
            use_wandb=False,
        )

        processed = tuner.preprocess_data(
            sample_dataset,
            max_source_length=128,
            max_target_length=64,
        )

        assert "input_ids" in processed.column_names
        assert "labels" in processed.column_names
        assert len(processed) == len(sample_dataset)

    def test_preprocess_data_classification(self, sample_dataset):
        """Test data preprocessing for classification."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="classification",
            device="cpu",
            use_wandb=False,
        )

        processed = tuner.preprocess_data(
            sample_dataset,
            max_source_length=128,
        )

        assert "input_ids" in processed.column_names
        assert "labels" in processed.column_names

    @pytest.mark.slow
    def test_train_minimal(self, sample_dataset, temp_dir):
        """Test minimal training run."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cpu",
            use_wandb=False,
        )

        metrics = tuner.train(
            train_dataset=sample_dataset,
            epochs=1,
            batch_size=2,
            output_dir=str(temp_dir / "model"),
        )

        assert isinstance(metrics, dict)
        assert "train_loss" in metrics or "loss" in metrics

    def test_save_and_load(self, temp_dir):
        """Test saving and loading model."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cpu",
            use_wandb=False,
        )

        output_dir = str(temp_dir / "saved_model")
        tuner.save(output_dir)

        assert Path(output_dir).exists()
        assert (Path(output_dir) / "config.yaml").exists()
        assert (Path(output_dir) / "config.json").exists()

        # Load model
        loaded_tuner = FineTuner.load(output_dir, task="summarization")
        assert loaded_tuner.task == "summarization"

    @pytest.mark.gpu
    def test_gpu_training(self, sample_dataset, temp_dir, gpu_available):
        """Test training on GPU if available."""
        if not gpu_available:
            pytest.skip("GPU not available")

        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cuda",
            use_wandb=False,
        )

        assert tuner.device == torch.device("cuda")

        metrics = tuner.train(
            train_dataset=sample_dataset,
            epochs=1,
            batch_size=2,
            output_dir=str(temp_dir / "model"),
        )

        assert isinstance(metrics, dict)
