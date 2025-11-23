"""
Advanced monitoring and observability utilities.
"""

import time
import psutil
import logging
from typing import Dict, Any, Optional, Callable
from functools import wraps
from dataclasses import dataclass, field
from datetime import datetime
import json

try:
    from prometheus_client import Counter, Histogram, Gauge, Summary
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class MetricsCollector:
    """Collect and track various metrics."""

    training_loss: list = field(default_factory=list)
    validation_loss: list = field(default_factory=list)
    learning_rates: list = field(default_factory=list)
    gpu_memory: list = field(default_factory=list)
    cpu_usage: list = field(default_factory=list)
    timestamps: list = field(default_factory=list)

    def record_training_step(
        self,
        loss: float,
        learning_rate: float,
        gpu_memory_mb: Optional[float] = None,
    ):
        """Record metrics for a training step."""
        self.training_loss.append(loss)
        self.learning_rates.append(learning_rate)
        self.timestamps.append(datetime.now())

        if gpu_memory_mb:
            self.gpu_memory.append(gpu_memory_mb)

        cpu_percent = psutil.cpu_percent(interval=0.1)
        self.cpu_usage.append(cpu_percent)

    def record_validation_step(self, loss: float):
        """Record validation metrics."""
        self.validation_loss.append(loss)

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        return {
            "avg_training_loss": sum(self.training_loss) / len(self.training_loss) if self.training_loss else 0,
            "avg_validation_loss": sum(self.validation_loss) / len(self.validation_loss) if self.validation_loss else 0,
            "avg_cpu_usage": sum(self.cpu_usage) / len(self.cpu_usage) if self.cpu_usage else 0,
            "avg_gpu_memory_mb": sum(self.gpu_memory) / len(self.gpu_memory) if self.gpu_memory else 0,
            "total_steps": len(self.training_loss),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "training_loss": self.training_loss,
            "validation_loss": self.validation_loss,
            "learning_rates": self.learning_rates,
            "gpu_memory": self.gpu_memory,
            "cpu_usage": self.cpu_usage,
            "timestamps": [ts.isoformat() for ts in self.timestamps],
            "summary": self.get_summary(),
        }


class PrometheusMetrics:
    """Prometheus metrics for production monitoring."""

    def __init__(self, enabled: bool = True):
        """Initialize Prometheus metrics."""
        self.enabled = enabled and PROMETHEUS_AVAILABLE

        if self.enabled:
            self.training_loss = Histogram(
                'training_loss',
                'Training loss per batch',
                buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
            )
            self.validation_loss = Gauge(
                'validation_loss',
                'Validation loss'
            )
            self.inference_duration = Histogram(
                'inference_duration_seconds',
                'Inference duration in seconds',
                buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
            )
            self.model_predictions = Counter(
                'model_predictions_total',
                'Total number of model predictions'
            )
            self.gpu_memory_used = Gauge(
                'gpu_memory_used_bytes',
                'GPU memory used in bytes'
            )
            self.cpu_usage_percent = Gauge(
                'cpu_usage_percent',
                'CPU usage percentage'
            )
            self.errors = Counter(
                'errors_total',
                'Total number of errors',
                ['error_type']
            )

    def record_training_loss(self, loss: float):
        """Record training loss."""
        if self.enabled:
            self.training_loss.observe(loss)

    def record_validation_loss(self, loss: float):
        """Record validation loss."""
        if self.enabled:
            self.validation_loss.set(loss)

    def record_inference_time(self, duration: float):
        """Record inference duration."""
        if self.enabled:
            self.inference_duration.observe(duration)

    def increment_predictions(self):
        """Increment prediction counter."""
        if self.enabled:
            self.model_predictions.inc()

    def record_error(self, error_type: str):
        """Record an error."""
        if self.enabled:
            self.errors.labels(error_type=error_type).inc()


def monitor_performance(func: Callable) -> Callable:
    """
    Decorator to monitor function performance.

    Args:
        func: Function to monitor

    Returns:
        Wrapped function with performance monitoring
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        try:
            result = func(*args, **kwargs)
            success = True
        except Exception as e:
            success = False
            raise e
        finally:
            end_time = time.time()
            end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

            duration = end_time - start_time
            memory_delta = end_memory - start_memory

            logger.info(
                f"Performance metrics for {func.__name__}: "
                f"duration={duration:.2f}s, "
                f"memory_delta={memory_delta:.2f}MB, "
                f"success={success}"
            )

        return result

    return wrapper


class SystemMonitor:
    """Monitor system resources."""

    @staticmethod
    def get_gpu_memory() -> Dict[str, float]:
        """Get GPU memory usage."""
        try:
            import torch
            if torch.cuda.is_available():
                return {
                    "allocated_mb": torch.cuda.memory_allocated() / 1024 / 1024,
                    "reserved_mb": torch.cuda.memory_reserved() / 1024 / 1024,
                    "max_allocated_mb": torch.cuda.max_memory_allocated() / 1024 / 1024,
                }
        except ImportError:
            pass

        return {"allocated_mb": 0, "reserved_mb": 0, "max_allocated_mb": 0}

    @staticmethod
    def get_cpu_usage() -> Dict[str, float]:
        """Get CPU usage."""
        return {
            "percent": psutil.cpu_percent(interval=1),
            "count": psutil.cpu_count(),
        }

    @staticmethod
    def get_memory_usage() -> Dict[str, float]:
        """Get RAM usage."""
        memory = psutil.virtual_memory()
        return {
            "total_gb": memory.total / 1024 / 1024 / 1024,
            "used_gb": memory.used / 1024 / 1024 / 1024,
            "percent": memory.percent,
        }

    @staticmethod
    def get_disk_usage() -> Dict[str, float]:
        """Get disk usage."""
        disk = psutil.disk_usage('/')
        return {
            "total_gb": disk.total / 1024 / 1024 / 1024,
            "used_gb": disk.used / 1024 / 1024 / 1024,
            "percent": disk.percent,
        }

    @classmethod
    def get_system_status(cls) -> Dict[str, Any]:
        """Get complete system status."""
        return {
            "gpu": cls.get_gpu_memory(),
            "cpu": cls.get_cpu_usage(),
            "memory": cls.get_memory_usage(),
            "disk": cls.get_disk_usage(),
            "timestamp": datetime.now().isoformat(),
        }


class TrainingMonitor:
    """Monitor training progress and health."""

    def __init__(self, log_interval: int = 10):
        """
        Initialize training monitor.

        Args:
            log_interval: Steps between logging
        """
        self.log_interval = log_interval
        self.metrics = MetricsCollector()
        self.prometheus = PrometheusMetrics()
        self.step_count = 0

    def on_train_step(
        self,
        loss: float,
        learning_rate: float,
        batch_size: int,
    ):
        """Called after each training step."""
        self.step_count += 1

        # Collect metrics
        gpu_memory = SystemMonitor.get_gpu_memory()
        self.metrics.record_training_step(
            loss=loss,
            learning_rate=learning_rate,
            gpu_memory_mb=gpu_memory["allocated_mb"],
        )

        # Update Prometheus
        self.prometheus.record_training_loss(loss)
        self.prometheus.gpu_memory_used.set(gpu_memory["allocated_mb"] * 1024 * 1024)

        # Log periodically
        if self.step_count % self.log_interval == 0:
            logger.info(
                f"Step {self.step_count}: "
                f"loss={loss:.4f}, "
                f"lr={learning_rate:.2e}, "
                f"gpu={gpu_memory['allocated_mb']:.1f}MB"
            )

    def on_validation_step(self, loss: float):
        """Called after validation."""
        self.metrics.record_validation_step(loss)
        self.prometheus.record_validation_loss(loss)

        logger.info(f"Validation loss: {loss:.4f}")

    def get_summary(self) -> Dict[str, Any]:
        """Get training summary."""
        return self.metrics.get_summary()

    def save_metrics(self, filepath: str):
        """Save metrics to file."""
        with open(filepath, 'w') as f:
            json.dump(self.metrics.to_dict(), f, indent=2)

        logger.info(f"Metrics saved to {filepath}")
