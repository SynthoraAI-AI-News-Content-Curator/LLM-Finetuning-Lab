"""
Unit tests for utility functions.
"""

import pytest
import torch
from pathlib import Path

from src.utils.device_utils import get_device, get_device_info
from src.utils.config_utils import load_config, validate_config
from src.utils.logging_utils import setup_logger


class TestDeviceUtils:
    """Test device utility functions."""

    def test_get_device(self):
        """Test getting available device."""
        device = get_device()
        assert isinstance(device, torch.device)

    def test_get_device_cpu(self):
        """Test forcing CPU device."""
        device = get_device("cpu")
        assert device == torch.device("cpu")

    def test_get_device_info(self):
        """Test getting device information."""
        info = get_device_info()
        assert isinstance(info, dict)
        assert "device_type" in info


class TestConfigUtils:
    """Test configuration utility functions."""

    def test_load_config_yaml(self, temp_dir):
        """Test loading YAML configuration."""
        import yaml

        config_data = {
            "model": {"name": "test-model"},
            "training": {"epochs": 3},
        }

        config_path = temp_dir / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        loaded = load_config(str(config_path))
        assert loaded["model"]["name"] == "test-model"
        assert loaded["training"]["epochs"] == 3

    def test_validate_config(self):
        """Test configuration validation."""
        valid_config = {
            "model": {"name": "test-model"},
            "training": {"epochs": 3, "batch_size": 8},
        }

        is_valid, errors = validate_config(valid_config)
        assert is_valid
        assert len(errors) == 0


class TestLoggingUtils:
    """Test logging utility functions."""

    def test_setup_logger(self):
        """Test logger setup."""
        logger = setup_logger("test_logger", level="INFO")
        assert logger is not None
        assert logger.name == "test_logger"

    def test_setup_logger_file(self, temp_dir):
        """Test logger with file output."""
        log_file = temp_dir / "test.log"
        logger = setup_logger("test_file_logger", log_file=str(log_file))

        logger.info("Test message")
        assert log_file.exists()
