"""Training configuration management."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import yaml


@dataclass
class TrainerConfig:
    """Configuration for model training."""

    # Model config
    model: Dict[str, Any] = field(default_factory=lambda: {
        "name": "google/flan-t5-base",
        "max_length": 512,
    })

    # Training config
    training: Dict[str, Any] = field(default_factory=lambda: {
        "batch_size": 8,
        "learning_rate": 5e-5,
        "epochs": 3,
        "warmup_steps": 500,
        "weight_decay": 0.01,
        "gradient_accumulation_steps": 1,
    })

    # Data config
    data: Dict[str, Any] = field(default_factory=lambda: {
        "max_source_length": 1024,
        "max_target_length": 200,
        "train_split": 0.8,
        "val_split": 0.1,
        "test_split": 0.1,
    })

    # Optimization config
    optimization: Dict[str, Any] = field(default_factory=lambda: {
        "use_fp16": True,
        "gradient_checkpointing": False,
        "use_8bit": False,
    })

    @classmethod
    def from_yaml(cls, path: str) -> "TrainerConfig":
        """Load configuration from YAML file."""
        with open(path) as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "TrainerConfig":
        """Create configuration from dictionary."""
        return cls(
            model=config_dict.get("model", {}),
            training=config_dict.get("training", {}),
            data=config_dict.get("data", {}),
            optimization=config_dict.get("optimization", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "model": self.model,
            "training": self.training,
            "data": self.data,
            "optimization": self.optimization,
        }

    def save(self, path: str):
        """Save configuration to YAML file."""
        with open(path, "w") as f:
            yaml.dump(self.to_dict(), f)
