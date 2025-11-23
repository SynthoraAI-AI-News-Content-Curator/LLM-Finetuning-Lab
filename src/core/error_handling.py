"""
Robust error handling and recovery mechanisms.
"""

import time
import logging
from typing import Callable, Optional, Any, Type
from functools import wraps
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ErrorSeverity(Enum):
    """Error severity levels."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class RetryConfig:
    """Configuration for retry logic."""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


class ModelTrainingError(Exception):
    """Base exception for model training errors."""
    pass


class DataLoadingError(Exception):
    """Exception for data loading errors."""
    pass


class ModelExportError(Exception):
    """Exception for model export errors."""
    pass


class ConfigurationError(Exception):
    """Exception for configuration errors."""
    pass


class ResourceError(Exception):
    """Exception for resource-related errors (GPU, memory, etc.)."""
    pass


def retry_with_backoff(
    config: Optional[RetryConfig] = None,
    exceptions: tuple = (Exception,),
):
    """
    Decorator for retrying functions with exponential backoff.

    Args:
        config: Retry configuration
        exceptions: Tuple of exceptions to catch and retry

    Returns:
        Decorated function with retry logic
    """
    if config is None:
        config = RetryConfig()

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            delay = config.initial_delay

            for attempt in range(config.max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    if attempt == config.max_attempts - 1:
                        logger.error(
                            f"Function {func.__name__} failed after {config.max_attempts} attempts: {e}"
                        )
                        raise

                    logger.warning(
                        f"Function {func.__name__} failed (attempt {attempt + 1}/{config.max_attempts}): {e}. "
                        f"Retrying in {delay:.2f}s..."
                    )

                    time.sleep(delay)

                    # Exponential backoff
                    delay = min(delay * config.exponential_base, config.max_delay)

                    if config.jitter:
                        import random
                        delay *= (0.5 + random.random())

            return None

        return wrapper

    return decorator


class CircuitBreaker:
    """
    Circuit breaker pattern implementation.

    Prevents cascading failures by temporarily blocking operations
    that are likely to fail.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        expected_exception: Type[Exception] = Exception,
    ):
        """
        Initialize circuit breaker.

        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds before attempting to close circuit
            expected_exception: Exception type to monitor
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception

        self.failure_count = 0
        self.last_failure_time = None
        self.state = "closed"  # closed, open, half_open

    def call(self, func: Callable, *args, **kwargs) -> Any:
        """
        Call function through circuit breaker.

        Args:
            func: Function to call
            *args: Function arguments
            **kwargs: Function keyword arguments

        Returns:
            Function result

        Raises:
            Exception: If circuit is open or function fails
        """
        if self.state == "open":
            if time.time() - self.last_failure_time >= self.recovery_timeout:
                self.state = "half_open"
                logger.info("Circuit breaker entering half-open state")
            else:
                raise Exception("Circuit breaker is OPEN")

        try:
            result = func(*args, **kwargs)

            if self.state == "half_open":
                self.state = "closed"
                self.failure_count = 0
                logger.info("Circuit breaker closed")

            return result

        except self.expected_exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()

            if self.failure_count >= self.failure_threshold:
                self.state = "open"
                logger.error(f"Circuit breaker opened after {self.failure_count} failures")

            raise e


def safe_execute(
    func: Callable,
    *args,
    default_return: Any = None,
    log_errors: bool = True,
    **kwargs
) -> Any:
    """
    Safely execute a function with error handling.

    Args:
        func: Function to execute
        *args: Function arguments
        default_return: Value to return on error
        log_errors: Whether to log errors
        **kwargs: Function keyword arguments

    Returns:
        Function result or default_return on error
    """
    try:
        return func(*args, **kwargs)
    except Exception as e:
        if log_errors:
            logger.error(f"Error executing {func.__name__}: {e}", exc_info=True)
        return default_return


class ErrorHandler:
    """Centralized error handling."""

    def __init__(self):
        """Initialize error handler."""
        self.error_counts = {}
        self.error_history = []

    def handle_error(
        self,
        error: Exception,
        context: Optional[dict] = None,
        severity: ErrorSeverity = ErrorSeverity.MEDIUM,
    ):
        """
        Handle an error with proper logging and tracking.

        Args:
            error: The exception that occurred
            context: Additional context about the error
            severity: Error severity level
        """
        error_type = type(error).__name__

        # Track error count
        self.error_counts[error_type] = self.error_counts.get(error_type, 0) + 1

        # Log error
        log_msg = f"[{severity.value.upper()}] {error_type}: {error}"
        if context:
            log_msg += f" | Context: {context}"

        if severity in [ErrorSeverity.HIGH, ErrorSeverity.CRITICAL]:
            logger.error(log_msg, exc_info=True)
        else:
            logger.warning(log_msg)

        # Store in history
        self.error_history.append({
            "type": error_type,
            "message": str(error),
            "severity": severity.value,
            "context": context,
            "timestamp": time.time(),
        })

    def get_error_stats(self) -> dict:
        """Get error statistics."""
        return {
            "error_counts": self.error_counts,
            "total_errors": sum(self.error_counts.values()),
            "recent_errors": self.error_history[-10:],
        }


# Global error handler instance
error_handler = ErrorHandler()
