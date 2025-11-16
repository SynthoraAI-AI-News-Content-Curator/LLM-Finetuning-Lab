"""Tests for data loading functionality."""

import pytest
import tempfile
import json
from pathlib import Path
from src.data import DataLoader


class TestDataLoader:
    """Test DataLoader functionality."""

    def test_from_json(self):
        """Test loading data from JSON."""
        # Create temporary JSON file
        data = [
            {"content": "Article 1", "summary": "Summary 1"},
            {"content": "Article 2", "summary": "Summary 2"},
        ]

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            # Load dataset
            dataset = DataLoader.from_json(temp_path)

            assert len(dataset) == 2
            assert "content" in dataset.column_names
            assert "summary" in dataset.column_names
        finally:
            Path(temp_path).unlink()

    def test_split_dataset(self):
        """Test dataset splitting."""
        from datasets import Dataset

        # Create sample dataset
        data = {
            "content": [f"Article {i}" for i in range(100)],
            "summary": [f"Summary {i}" for i in range(100)],
        }
        dataset = Dataset.from_dict(data)

        # Split dataset
        splits = DataLoader.split_dataset(
            dataset,
            train_size=0.8,
            val_size=0.1,
            test_size=0.1,
        )

        assert "train" in splits
        assert "validation" in splits
        assert "test" in splits
        assert len(splits["train"]) == 80
        assert len(splits["validation"]) == 10
        assert len(splits["test"]) == 10
