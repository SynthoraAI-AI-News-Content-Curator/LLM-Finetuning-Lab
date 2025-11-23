"""
Pytest configuration and fixtures for LLM Fine-Tuning Lab tests.
"""

import os
import sys
import pytest
import torch
import tempfile
from pathlib import Path
from typing import Dict, Any
from unittest.mock import MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def test_config() -> Dict[str, Any]:
    """Provide test configuration."""
    return {
        "model": {
            "name": "google/flan-t5-small",
            "max_length": 128,
        },
        "training": {
            "batch_size": 2,
            "learning_rate": 5e-5,
            "epochs": 1,
            "warmup_steps": 10,
            "weight_decay": 0.01,
        },
        "data": {
            "max_source_length": 128,
            "max_target_length": 64,
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1,
        },
    }


@pytest.fixture(scope="session")
def sample_dataset():
    """Provide sample dataset for testing."""
    from datasets import Dataset

    data = {
        "content": [
            "This is a sample article about government policy.",
            "Another article discussing economic reforms.",
            "Article about healthcare legislation.",
        ],
        "summary": [
            "Government policy article.",
            "Economic reforms discussion.",
            "Healthcare legislation.",
        ],
        "label": [0, 1, 2],
        "topics": [["politics"], ["economy"], ["healthcare"]],
    }

    return Dataset.from_dict(data)


@pytest.fixture(scope="function")
def temp_dir():
    """Provide temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture(scope="session")
def mock_model():
    """Provide mock model for testing."""
    model = MagicMock()
    model.device = torch.device("cpu")
    model.eval.return_value = model
    model.train.return_value = model
    return model


@pytest.fixture(scope="session")
def mock_tokenizer():
    """Provide mock tokenizer for testing."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("google/flan-t5-small")


@pytest.fixture(autouse=True)
def reset_environment():
    """Reset environment variables after each test."""
    original_env = os.environ.copy()
    yield
    os.environ.clear()
    os.environ.update(original_env)


@pytest.fixture(scope="session")
def gpu_available():
    """Check if GPU is available for testing."""
    return torch.cuda.is_available()


def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU (deselect with '-m \"not gpu\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "e2e: marks tests as end-to-end tests"
    )
