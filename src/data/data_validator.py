"""
Data validation and quality checks for production systems.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import re

try:
    from pydantic import BaseModel, Field, validator
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False

logger = logging.getLogger(__name__)


class ValidationSeverity(Enum):
    """Validation issue severity."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass
class ValidationIssue:
    """Data validation issue."""
    field: str
    message: str
    severity: ValidationSeverity
    value: Optional[Any] = None


class DataValidator:
    """Validate data quality for training and inference."""

    def __init__(self):
        """Initialize data validator."""
        self.issues = []

    def validate_text(
        self,
        text: str,
        min_length: int = 10,
        max_length: int = 10000,
        required: bool = True,
    ) -> bool:
        """
        Validate text field.

        Args:
            text: Text to validate
            min_length: Minimum length
            max_length: Maximum length
            required: Whether text is required

        Returns:
            Whether text is valid
        """
        if not text or not text.strip():
            if required:
                self.issues.append(ValidationIssue(
                    field="text",
                    message="Text is required",
                    severity=ValidationSeverity.ERROR,
                ))
                return False
            return True

        text_len = len(text.strip())

        if text_len < min_length:
            self.issues.append(ValidationIssue(
                field="text",
                message=f"Text too short: {text_len} < {min_length}",
                severity=ValidationSeverity.WARNING,
                value=text_len,
            ))
            return False

        if text_len > max_length:
            self.issues.append(ValidationIssue(
                field="text",
                message=f"Text too long: {text_len} > {max_length}",
                severity=ValidationSeverity.ERROR,
                value=text_len,
            ))
            return False

        return True

    def validate_label(
        self,
        label: Any,
        valid_labels: Optional[List[Any]] = None,
    ) -> bool:
        """
        Validate label field.

        Args:
            label: Label to validate
            valid_labels: List of valid labels

        Returns:
            Whether label is valid
        """
        if label is None:
            self.issues.append(ValidationIssue(
                field="label",
                message="Label is required",
                severity=ValidationSeverity.ERROR,
            ))
            return False

        if valid_labels and label not in valid_labels:
            self.issues.append(ValidationIssue(
                field="label",
                message=f"Invalid label: {label}",
                severity=ValidationSeverity.ERROR,
                value=label,
            ))
            return False

        return True

    def check_language(self, text: str, expected_language: str = "en") -> bool:
        """
        Check if text is in expected language.

        Args:
            text: Text to check
            expected_language: Expected language code

        Returns:
            Whether language matches
        """
        try:
            from langdetect import detect
            detected = detect(text)

            if detected != expected_language:
                self.issues.append(ValidationIssue(
                    field="text",
                    message=f"Unexpected language: {detected} (expected {expected_language})",
                    severity=ValidationSeverity.WARNING,
                    value=detected,
                ))
                return False

        except Exception as e:
            logger.warning(f"Language detection failed: {e}")

        return True

    def check_profanity(self, text: str) -> bool:
        """
        Check for profanity in text.

        Args:
            text: Text to check

        Returns:
            Whether text is clean
        """
        try:
            from better_profanity import profanity

            if profanity.contains_profanity(text):
                self.issues.append(ValidationIssue(
                    field="text",
                    message="Text contains profanity",
                    severity=ValidationSeverity.WARNING,
                ))
                return False

        except ImportError:
            pass

        return True

    def check_pii(self, text: str) -> bool:
        """
        Check for personally identifiable information.

        Args:
            text: Text to check

        Returns:
            Whether text is clean of PII
        """
        # Basic PII patterns
        patterns = {
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
            'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
        }

        for pii_type, pattern in patterns.items():
            if re.search(pattern, text):
                self.issues.append(ValidationIssue(
                    field="text",
                    message=f"Potential PII detected: {pii_type}",
                    severity=ValidationSeverity.ERROR,
                ))
                return False

        return True

    def validate_dataset(
        self,
        data: List[Dict[str, Any]],
        schema: Dict[str, Any],
    ) -> Tuple[bool, List[ValidationIssue]]:
        """
        Validate entire dataset.

        Args:
            data: Dataset to validate
            schema: Expected schema

        Returns:
            Tuple of (is_valid, issues)
        """
        self.issues = []

        if not data:
            self.issues.append(ValidationIssue(
                field="dataset",
                message="Dataset is empty",
                severity=ValidationSeverity.ERROR,
            ))
            return False, self.issues

        # Check each record
        for i, record in enumerate(data):
            # Check required fields
            for field, requirements in schema.items():
                if requirements.get('required', False) and field not in record:
                    self.issues.append(ValidationIssue(
                        field=f"record_{i}.{field}",
                        message=f"Missing required field: {field}",
                        severity=ValidationSeverity.ERROR,
                    ))

                # Validate field value
                if field in record:
                    value = record[field]
                    field_type = requirements.get('type')

                    if field_type == 'text':
                        self.validate_text(
                            value,
                            min_length=requirements.get('min_length', 10),
                            max_length=requirements.get('max_length', 10000),
                        )

                    elif field_type == 'label':
                        self.validate_label(
                            value,
                            valid_labels=requirements.get('valid_values'),
                        )

        # Calculate statistics
        error_count = sum(1 for issue in self.issues if issue.severity == ValidationSeverity.ERROR)

        return error_count == 0, self.issues

    def get_validation_report(self) -> Dict[str, Any]:
        """
        Get validation report.

        Returns:
            Validation report dictionary
        """
        return {
            'total_issues': len(self.issues),
            'errors': sum(1 for i in self.issues if i.severity == ValidationSeverity.ERROR),
            'warnings': sum(1 for i in self.issues if i.severity == ValidationSeverity.WARNING),
            'issues': [
                {
                    'field': i.field,
                    'message': i.message,
                    'severity': i.severity.value,
                    'value': i.value,
                }
                for i in self.issues
            ],
        }


class SchemaValidator:
    """Validate data schemas."""

    @staticmethod
    def validate_summarization_schema(data: Dict[str, Any]) -> bool:
        """Validate summarization data schema."""
        required_fields = ['content', 'summary']

        for field in required_fields:
            if field not in data:
                logger.error(f"Missing required field: {field}")
                return False

        return True

    @staticmethod
    def validate_classification_schema(data: Dict[str, Any]) -> bool:
        """Validate classification data schema."""
        required_fields = ['content', 'label']

        for field in required_fields:
            if field not in data:
                logger.error(f"Missing required field: {field}")
                return False

        return True


class DataQualityChecker:
    """Check data quality metrics."""

    @staticmethod
    def check_class_balance(
        labels: List[Any],
        threshold: float = 0.1,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if classes are balanced.

        Args:
            labels: List of labels
            threshold: Minimum proportion for smallest class

        Returns:
            Tuple of (is_balanced, statistics)
        """
        from collections import Counter

        label_counts = Counter(labels)
        total = len(labels)

        proportions = {
            label: count / total
            for label, count in label_counts.items()
        }

        min_proportion = min(proportions.values())
        is_balanced = min_proportion >= threshold

        return is_balanced, {
            'label_counts': dict(label_counts),
            'proportions': proportions,
            'min_proportion': min_proportion,
            'is_balanced': is_balanced,
        }

    @staticmethod
    def check_duplicate_rate(
        texts: List[str],
        threshold: float = 0.05,
    ) -> Tuple[bool, float]:
        """
        Check duplicate rate in dataset.

        Args:
            texts: List of texts
            threshold: Maximum acceptable duplicate rate

        Returns:
            Tuple of (is_acceptable, duplicate_rate)
        """
        unique_texts = set(texts)
        duplicate_rate = 1 - (len(unique_texts) / len(texts))

        return duplicate_rate <= threshold, duplicate_rate
