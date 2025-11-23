"""
Production-ready configuration management with validation and secrets handling.
"""

import os
from typing import Any, Dict, Optional
from pathlib import Path
from dataclasses import dataclass, field
import yaml
import json
from enum import Enum

try:
    from pydantic import BaseModel, Field, validator
    from pydantic_settings import BaseSettings
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False


class Environment(str, Enum):
    """Application environment."""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "google/flan-t5-base"
    max_length: int = 512
    quantization_bits: Optional[int] = None
    device: str = "auto"
    cache_dir: Optional[str] = None


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 8
    learning_rate: float = 5e-5
    epochs: int = 3
    warmup_steps: int = 500
    weight_decay: float = 0.01
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    fp16: bool = True
    logging_steps: int = 100
    save_steps: int = 500
    eval_steps: int = 500


@dataclass
class DataConfig:
    """Data configuration."""
    max_source_length: int = 1024
    max_target_length: int = 200
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    num_workers: int = 4
    prefetch_factor: int = 2


@dataclass
class APIConfig:
    """API server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    timeout: int = 300
    max_requests: int = 1000
    enable_auth: bool = True
    enable_cors: bool = True
    rate_limit_per_minute: int = 60


@dataclass
class MonitoringConfig:
    """Monitoring configuration."""
    enable_prometheus: bool = True
    enable_wandb: bool = False
    wandb_project: str = "synthoraai-finetuning"
    log_level: str = "INFO"
    metrics_port: int = 9090


@dataclass
class SecurityConfig:
    """Security configuration."""
    api_key: Optional[str] = None
    jwt_secret: Optional[str] = None
    jwt_expiry_hours: int = 24
    enable_https: bool = True
    allowed_origins: list = field(default_factory=lambda: ["*"])


@dataclass
class StorageConfig:
    """Storage configuration."""
    base_dir: str = "data"
    models_dir: str = "models"
    checkpoints_dir: str = "checkpoints"
    logs_dir: str = "logs"
    cache_dir: str = "cache"
    use_s3: bool = False
    s3_bucket: Optional[str] = None
    use_gcs: bool = False
    gcs_bucket: Optional[str] = None


class Config:
    """Main configuration manager."""

    def __init__(
        self,
        config_path: Optional[str] = None,
        environment: Environment = Environment.DEVELOPMENT,
    ):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to configuration file
            environment: Application environment
        """
        self.environment = environment
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.api = APIConfig()
        self.monitoring = MonitoringConfig()
        self.security = SecurityConfig()
        self.storage = StorageConfig()

        if config_path:
            self.load_from_file(config_path)

        self.load_from_env()

    def load_from_file(self, config_path: str):
        """
        Load configuration from file.

        Args:
            config_path: Path to configuration file (YAML or JSON)
        """
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(path) as f:
            if path.suffix in ['.yaml', '.yml']:
                data = yaml.safe_load(f)
            elif path.suffix == '.json':
                data = json.load(f)
            else:
                raise ValueError(f"Unsupported config file format: {path.suffix}")

        self._update_from_dict(data)

    def load_from_env(self):
        """Load configuration from environment variables."""
        # Model config
        if os.getenv('MODEL_NAME'):
            self.model.name = os.getenv('MODEL_NAME')
        if os.getenv('MODEL_DEVICE'):
            self.model.device = os.getenv('MODEL_DEVICE')

        # Training config
        if os.getenv('BATCH_SIZE'):
            self.training.batch_size = int(os.getenv('BATCH_SIZE'))
        if os.getenv('LEARNING_RATE'):
            self.training.learning_rate = float(os.getenv('LEARNING_RATE'))
        if os.getenv('EPOCHS'):
            self.training.epochs = int(os.getenv('EPOCHS'))

        # API config
        if os.getenv('API_HOST'):
            self.api.host = os.getenv('API_HOST')
        if os.getenv('API_PORT'):
            self.api.port = int(os.getenv('API_PORT'))

        # Security config
        if os.getenv('API_KEY'):
            self.security.api_key = os.getenv('API_KEY')
        if os.getenv('JWT_SECRET'):
            self.security.jwt_secret = os.getenv('JWT_SECRET')

        # Monitoring config
        if os.getenv('WANDB_PROJECT'):
            self.monitoring.wandb_project = os.getenv('WANDB_PROJECT')
        if os.getenv('LOG_LEVEL'):
            self.monitoring.log_level = os.getenv('LOG_LEVEL')

        # Storage config
        if os.getenv('S3_BUCKET'):
            self.storage.s3_bucket = os.getenv('S3_BUCKET')
            self.storage.use_s3 = True
        if os.getenv('GCS_BUCKET'):
            self.storage.gcs_bucket = os.getenv('GCS_BUCKET')
            self.storage.use_gcs = True

    def _update_from_dict(self, data: Dict[str, Any]):
        """Update configuration from dictionary."""
        for key, value in data.items():
            if key == 'model' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.model, k):
                        setattr(self.model, k, v)
            elif key == 'training' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.training, k):
                        setattr(self.training, k, v)
            elif key == 'data' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.data, k):
                        setattr(self.data, k, v)
            elif key == 'api' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.api, k):
                        setattr(self.api, k, v)
            elif key == 'monitoring' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.monitoring, k):
                        setattr(self.monitoring, k, v)
            elif key == 'security' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.security, k):
                        setattr(self.security, k, v)
            elif key == 'storage' and isinstance(value, dict):
                for k, v in value.items():
                    if hasattr(self.storage, k):
                        setattr(self.storage, k, v)

    def validate(self) -> tuple[bool, list]:
        """
        Validate configuration.

        Returns:
            Tuple of (is_valid, errors)
        """
        errors = []

        # Validate training config
        if self.training.batch_size <= 0:
            errors.append("Batch size must be positive")
        if self.training.learning_rate <= 0:
            errors.append("Learning rate must be positive")
        if self.training.epochs <= 0:
            errors.append("Epochs must be positive")

        # Validate data config
        total_split = self.data.train_split + self.data.val_split + self.data.test_split
        if not (0.99 <= total_split <= 1.01):
            errors.append(f"Data splits must sum to 1.0, got {total_split}")

        # Validate API config
        if self.api.port < 1024 or self.api.port > 65535:
            errors.append(f"Invalid API port: {self.api.port}")

        # Validate security config
        if self.environment == Environment.PRODUCTION:
            if self.api.enable_auth and not self.security.api_key:
                errors.append("API key required in production mode")
            if not self.security.jwt_secret:
                errors.append("JWT secret required in production mode")

        return len(errors) == 0, errors

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'environment': self.environment.value,
            'model': vars(self.model),
            'training': vars(self.training),
            'data': vars(self.data),
            'api': vars(self.api),
            'monitoring': vars(self.monitoring),
            'security': vars(self.security),
            'storage': vars(self.storage),
        }

    def save(self, output_path: str):
        """
        Save configuration to file.

        Args:
            output_path: Output file path
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            if path.suffix in ['.yaml', '.yml']:
                yaml.dump(self.to_dict(), f, default_flow_style=False)
            elif path.suffix == '.json':
                json.dump(self.to_dict(), f, indent=2)
            else:
                raise ValueError(f"Unsupported file format: {path.suffix}")


class SecretsManager:
    """Manage sensitive configuration data."""

    def __init__(self):
        """Initialize secrets manager."""
        self.secrets = {}

    def load_from_env(self):
        """Load secrets from environment variables."""
        secret_keys = [
            'API_KEY',
            'JWT_SECRET',
            'DB_PASSWORD',
            'AWS_ACCESS_KEY_ID',
            'AWS_SECRET_ACCESS_KEY',
            'WANDB_API_KEY',
        ]

        for key in secret_keys:
            value = os.getenv(key)
            if value:
                self.secrets[key] = value

    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """
        Get secret value.

        Args:
            key: Secret key
            default: Default value if not found

        Returns:
            Secret value
        """
        return self.secrets.get(key, default)

    def set(self, key: str, value: str):
        """
        Set secret value.

        Args:
            key: Secret key
            value: Secret value
        """
        self.secrets[key] = value


# Global instances
config = Config()
secrets_manager = SecretsManager()
