"""
A/B testing framework for model comparison and gradual rollout.
"""

import logging
import random
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

logger = logging.getLogger(__name__)


class VariantStrategy(Enum):
    """A/B test variant selection strategy."""
    RANDOM = "random"
    WEIGHTED = "weighted"
    USER_BASED = "user_based"
    STICKY = "sticky"


@dataclass
class Variant:
    """Model variant for A/B testing."""
    name: str
    model_path: str
    weight: float = 0.5
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ABTestConfig:
    """A/B test configuration."""
    name: str
    variants: List[Variant]
    strategy: VariantStrategy = VariantStrategy.RANDOM
    sticky: bool = False
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None


class ABTestManager:
    """Manage A/B tests for model deployment."""

    def __init__(self):
        """Initialize A/B test manager."""
        self.active_tests = {}
        self.variant_assignments = {}
        self.metrics = {}

    def create_test(
        self,
        test_name: str,
        variants: List[Variant],
        strategy: VariantStrategy = VariantStrategy.RANDOM,
        sticky: bool = False,
    ):
        """
        Create new A/B test.

        Args:
            test_name: Test name
            variants: List of model variants
            strategy: Variant selection strategy
            sticky: Whether to use sticky assignments
        """
        # Validate weights sum to 1.0
        total_weight = sum(v.weight for v in variants)
        if not (0.99 <= total_weight <= 1.01):
            raise ValueError(f"Variant weights must sum to 1.0, got {total_weight}")

        test_config = ABTestConfig(
            name=test_name,
            variants=variants,
            strategy=strategy,
            sticky=sticky,
            start_date=datetime.now(),
        )

        self.active_tests[test_name] = test_config
        self.metrics[test_name] = {
            variant.name: {
                'requests': 0,
                'errors': 0,
                'total_latency': 0.0,
                'predictions': [],
            }
            for variant in variants
        }

        logger.info(f"Created A/B test: {test_name} with {len(variants)} variants")

    def get_variant(
        self,
        test_name: str,
        user_id: Optional[str] = None,
    ) -> Optional[Variant]:
        """
        Get variant for user.

        Args:
            test_name: Test name
            user_id: User identifier for sticky assignments

        Returns:
            Selected variant
        """
        if test_name not in self.active_tests:
            logger.warning(f"Test not found: {test_name}")
            return None

        test = self.active_tests[test_name]

        # Check if test is active
        if test.end_date and datetime.now() > test.end_date:
            logger.warning(f"Test expired: {test_name}")
            return None

        # Sticky assignment
        if test.sticky and user_id:
            if user_id in self.variant_assignments.get(test_name, {}):
                variant_name = self.variant_assignments[test_name][user_id]
                return next((v for v in test.variants if v.name == variant_name), None)

        # Select variant based on strategy
        if test.strategy == VariantStrategy.RANDOM:
            variant = self._random_selection(test.variants)
        elif test.strategy == VariantStrategy.WEIGHTED:
            variant = self._weighted_selection(test.variants)
        elif test.strategy == VariantStrategy.USER_BASED:
            variant = self._user_based_selection(test.variants, user_id)
        else:
            variant = self._random_selection(test.variants)

        # Store sticky assignment
        if test.sticky and user_id:
            if test_name not in self.variant_assignments:
                self.variant_assignments[test_name] = {}
            self.variant_assignments[test_name][user_id] = variant.name

        return variant

    def _random_selection(self, variants: List[Variant]) -> Variant:
        """Random variant selection."""
        enabled_variants = [v for v in variants if v.enabled]
        return random.choice(enabled_variants)

    def _weighted_selection(self, variants: List[Variant]) -> Variant:
        """Weighted random variant selection."""
        enabled_variants = [v for v in variants if v.enabled]
        weights = [v.weight for v in enabled_variants]

        return random.choices(enabled_variants, weights=weights, k=1)[0]

    def _user_based_selection(
        self,
        variants: List[Variant],
        user_id: Optional[str],
    ) -> Variant:
        """User-based deterministic selection."""
        if not user_id:
            return self._random_selection(variants)

        # Use hash of user_id for deterministic selection
        enabled_variants = [v for v in variants if v.enabled]
        index = hash(user_id) % len(enabled_variants)
        return enabled_variants[index]

    def record_metric(
        self,
        test_name: str,
        variant_name: str,
        metric_type: str,
        value: float,
    ):
        """
        Record metric for variant.

        Args:
            test_name: Test name
            variant_name: Variant name
            metric_type: Metric type (latency, error, etc.)
            value: Metric value
        """
        if test_name not in self.metrics:
            return

        if variant_name not in self.metrics[test_name]:
            return

        variant_metrics = self.metrics[test_name][variant_name]

        if metric_type == 'request':
            variant_metrics['requests'] += 1
        elif metric_type == 'error':
            variant_metrics['errors'] += 1
        elif metric_type == 'latency':
            variant_metrics['total_latency'] += value

    def get_test_results(self, test_name: str) -> Dict[str, Any]:
        """
        Get A/B test results.

        Args:
            test_name: Test name

        Returns:
            Test results and statistics
        """
        if test_name not in self.metrics:
            return {}

        results = {}

        for variant_name, metrics in self.metrics[test_name].items():
            requests = metrics['requests']

            if requests > 0:
                avg_latency = metrics['total_latency'] / requests
                error_rate = metrics['errors'] / requests
            else:
                avg_latency = 0
                error_rate = 0

            results[variant_name] = {
                'requests': requests,
                'errors': metrics['errors'],
                'error_rate': error_rate,
                'avg_latency': avg_latency,
            }

        return results

    def end_test(self, test_name: str):
        """
        End A/B test.

        Args:
            test_name: Test name
        """
        if test_name in self.active_tests:
            self.active_tests[test_name].end_date = datetime.now()
            logger.info(f"Ended A/B test: {test_name}")


class FeatureFlags:
    """Feature flag management for gradual rollouts."""

    def __init__(self):
        """Initialize feature flags."""
        self.flags = {}

    def create_flag(
        self,
        flag_name: str,
        enabled: bool = False,
        rollout_percentage: float = 0.0,
    ):
        """
        Create feature flag.

        Args:
            flag_name: Flag name
            enabled: Whether flag is enabled
            rollout_percentage: Percentage of users to enable (0-100)
        """
        self.flags[flag_name] = {
            'enabled': enabled,
            'rollout_percentage': rollout_percentage,
            'created_at': datetime.now(),
        }

        logger.info(f"Created feature flag: {flag_name}")

    def is_enabled(
        self,
        flag_name: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """
        Check if feature is enabled for user.

        Args:
            flag_name: Flag name
            user_id: User identifier

        Returns:
            Whether feature is enabled
        """
        if flag_name not in self.flags:
            return False

        flag = self.flags[flag_name]

        if not flag['enabled']:
            return False

        # Full rollout
        if flag['rollout_percentage'] >= 100:
            return True

        # Partial rollout - use hash for deterministic selection
        if user_id:
            user_hash = hash(user_id)
            return (user_hash % 100) < flag['rollout_percentage']

        # Random selection if no user_id
        return random.random() * 100 < flag['rollout_percentage']

    def update_rollout(self, flag_name: str, percentage: float):
        """
        Update rollout percentage.

        Args:
            flag_name: Flag name
            percentage: New rollout percentage
        """
        if flag_name in self.flags:
            self.flags[flag_name]['rollout_percentage'] = percentage
            logger.info(f"Updated {flag_name} rollout to {percentage}%")

    def enable(self, flag_name: str):
        """Enable feature flag."""
        if flag_name in self.flags:
            self.flags[flag_name]['enabled'] = True
            logger.info(f"Enabled feature flag: {flag_name}")

    def disable(self, flag_name: str):
        """Disable feature flag."""
        if flag_name in self.flags:
            self.flags[flag_name]['enabled'] = False
            logger.info(f"Disabled feature flag: {flag_name}")
