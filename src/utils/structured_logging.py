"""
Structured logging for production environments.
"""

import logging
import sys
import json
from typing import Any, Dict, Optional
from datetime import datetime
from pathlib import Path
from pythonjsonlogger import jsonlogger


class StructuredLogger:
    """Production-ready structured logger."""

    def __init__(
        self,
        name: str,
        level: str = "INFO",
        log_file: Optional[str] = None,
        json_format: bool = True,
    ):
        """
        Initialize structured logger.

        Args:
            name: Logger name
            level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_file: Path to log file
            json_format: Whether to use JSON formatting
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        self.logger.handlers = []  # Clear existing handlers

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, level.upper()))

        if json_format:
            formatter = jsonlogger.JsonFormatter(
                '%(timestamp)s %(level)s %(name)s %(message)s %(pathname)s %(lineno)d'
            )
        else:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )

        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # File handler
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, level.upper()))
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def _add_context(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Add contextual information to log."""
        context = {
            "timestamp": datetime.now().isoformat(),
        }
        if extra:
            context.update(extra)
        return context

    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(message, extra=self._add_context(kwargs))

    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(message, extra=self._add_context(kwargs))

    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(message, extra=self._add_context(kwargs))

    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(message, extra=self._add_context(kwargs))

    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.logger.critical(message, extra=self._add_context(kwargs))

    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self.logger.exception(message, extra=self._add_context(kwargs))


class AuditLogger:
    """Logger for audit trails and compliance."""

    def __init__(self, log_file: str):
        """
        Initialize audit logger.

        Args:
            log_file: Path to audit log file
        """
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def log_event(
        self,
        event_type: str,
        user: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        """
        Log an audit event.

        Args:
            event_type: Type of event (e.g., 'model_training', 'model_export')
            user: User identifier
            details: Additional event details
        """
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "user": user,
            "details": details or {},
        }

        with open(self.log_file, 'a') as f:
            f.write(json.dumps(event) + '\n')


def setup_production_logging(
    app_name: str,
    log_dir: str = "logs",
    level: str = "INFO",
) -> StructuredLogger:
    """
    Setup production logging configuration.

    Args:
        app_name: Application name
        log_dir: Directory for log files
        level: Log level

    Returns:
        Configured structured logger
    """
    log_dir_path = Path(log_dir)
    log_dir_path.mkdir(parents=True, exist_ok=True)

    log_file = log_dir_path / f"{app_name}.log"

    return StructuredLogger(
        name=app_name,
        level=level,
        log_file=str(log_file),
        json_format=True,
    )
