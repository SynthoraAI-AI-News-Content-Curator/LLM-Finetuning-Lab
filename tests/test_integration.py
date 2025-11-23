"""
Integration tests for end-to-end workflows.
"""

import pytest
import tempfile
from pathlib import Path
from datasets import Dataset

from src.training.fine_tuner import FineTuner
from src.evaluation.evaluator import Evaluator
from src.data.data_loader import DataLoader


@pytest.mark.integration
class TestEndToEndWorkflow:
    """Test complete end-to-end workflows."""

    @pytest.mark.slow
    def test_complete_summarization_pipeline(self, sample_dataset, temp_dir):
        """Test complete summarization pipeline from data to model export."""
        # 1. Initialize fine-tuner
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="summarization",
            device="cpu",
            use_wandb=False,
        )

        # 2. Train model
        model_path = temp_dir / "trained_model"
        metrics = tuner.train(
            train_dataset=sample_dataset,
            eval_dataset=sample_dataset,
            epochs=1,
            batch_size=2,
            output_dir=str(model_path),
        )

        assert model_path.exists()
        assert isinstance(metrics, dict)

        # 3. Evaluate model
        eval_metrics = tuner.evaluate(sample_dataset, batch_size=2)
        assert isinstance(eval_metrics, dict)

        # 4. Save model
        save_path = temp_dir / "final_model"
        tuner.save(str(save_path))
        assert save_path.exists()

        # 5. Load and verify
        loaded_tuner = FineTuner.load(str(save_path), task="summarization")
        assert loaded_tuner.task == "summarization"

    @pytest.mark.slow
    def test_classification_workflow(self, sample_dataset, temp_dir):
        """Test classification workflow."""
        tuner = FineTuner(
            model_name="google/flan-t5-small",
            task="classification",
            device="cpu",
            use_wandb=False,
        )

        metrics = tuner.train(
            train_dataset=sample_dataset,
            epochs=1,
            batch_size=2,
            output_dir=str(temp_dir / "classifier"),
        )

        assert isinstance(metrics, dict)


@pytest.mark.integration
class TestDataPipeline:
    """Test data loading and processing pipeline."""

    def test_data_loader_from_dict(self):
        """Test DataLoader from dictionary."""
        data = {
            "content": ["Article 1", "Article 2"],
            "summary": ["Summary 1", "Summary 2"],
        }

        dataset = DataLoader.from_dict(data)
        assert len(dataset) == 2
        assert "content" in dataset.column_names

    def test_data_loader_from_json(self, temp_dir):
        """Test DataLoader from JSON file."""
        import json

        data = [
            {"content": "Article 1", "summary": "Summary 1"},
            {"content": "Article 2", "summary": "Summary 2"},
        ]

        json_path = temp_dir / "data.json"
        with open(json_path, "w") as f:
            json.dump(data, f)

        dataset = DataLoader.from_json(str(json_path))
        assert len(dataset) == 2
