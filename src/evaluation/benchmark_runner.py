"""Benchmark runner for comprehensive model evaluation."""

import logging
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime

from datasets import Dataset
import pandas as pd

from .evaluator import Evaluator

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """
    Run comprehensive benchmarks on fine-tuned models.

    Example:
        >>> runner = BenchmarkRunner()
        >>> results = runner.run_benchmark(
        ...     model=model,
        ...     tokenizer=tokenizer,
        ...     test_datasets={"news": news_test, "gov": gov_test}
        ... )
    """

    def __init__(self, output_dir: str = "benchmarks"):
        """
        Initialize benchmark runner.

        Args:
            output_dir: Directory to save benchmark results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initialized BenchmarkRunner, output: {output_dir}")

    def run_benchmark(
        self,
        model,
        tokenizer,
        test_datasets: Dict[str, Dataset],
        task: str = "summarization",
        metrics: Optional[List[str]] = None,
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        """
        Run benchmark on multiple test datasets.

        Args:
            model: Model to evaluate
            tokenizer: Tokenizer
            test_datasets: Dictionary of test datasets
            task: Task type
            metrics: Metrics to compute
            batch_size: Batch size

        Returns:
            Benchmark results
        """
        logger.info(f"Running benchmark on {len(test_datasets)} datasets")

        evaluator = Evaluator(
            model=model,
            tokenizer=tokenizer,
            task=task,
        )

        results = {
            "timestamp": datetime.now().isoformat(),
            "task": task,
            "model": model.config.name_or_path if hasattr(model, "config") else "unknown",
            "datasets": {},
        }

        for dataset_name, dataset in test_datasets.items():
            logger.info(f"Evaluating on {dataset_name}")

            dataset_results = evaluator.evaluate(
                dataset,
                batch_size=batch_size,
                metrics=metrics,
            )

            results["datasets"][dataset_name] = {
                "num_examples": len(dataset),
                "metrics": dataset_results,
            }

        # Compute aggregate metrics
        results["aggregate"] = self._compute_aggregate_metrics(results["datasets"])

        # Save results
        self._save_results(results)

        return results

    def _compute_aggregate_metrics(
        self,
        dataset_results: Dict[str, Dict[str, Any]],
    ) -> Dict[str, float]:
        """Compute aggregate metrics across datasets."""
        all_metrics = {}

        for dataset_name, data in dataset_results.items():
            metrics = data["metrics"]
            for metric_name, value in metrics.items():
                if metric_name not in all_metrics:
                    all_metrics[metric_name] = []
                all_metrics[metric_name].append(value)

        # Average across datasets
        aggregate = {
            metric: sum(values) / len(values)
            for metric, values in all_metrics.items()
        }

        return aggregate

    def _save_results(self, results: Dict[str, Any]):
        """Save benchmark results to JSON and CSV."""
        timestamp = results["timestamp"].replace(":", "-")

        # Save JSON
        json_path = self.output_dir / f"benchmark_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved JSON results to {json_path}")

        # Save CSV
        csv_data = []
        for dataset_name, data in results["datasets"].items():
            row = {
                "dataset": dataset_name,
                "num_examples": data["num_examples"],
                **data["metrics"],
            }
            csv_data.append(row)

        df = pd.DataFrame(csv_data)
        csv_path = self.output_dir / f"benchmark_{timestamp}.csv"
        df.to_csv(csv_path, index=False)
        logger.info(f"Saved CSV results to {csv_path}")

    def compare_models(
        self,
        models: Dict[str, Any],
        test_dataset: Dataset,
        task: str = "summarization",
    ) -> pd.DataFrame:
        """
        Compare multiple models on the same dataset.

        Args:
            models: Dictionary of {name: (model, tokenizer)}
            test_dataset: Test dataset
            task: Task type

        Returns:
            DataFrame with comparison results
        """
        logger.info(f"Comparing {len(models)} models")

        results = []

        for model_name, (model, tokenizer) in models.items():
            logger.info(f"Evaluating {model_name}")

            evaluator = Evaluator(
                model=model,
                tokenizer=tokenizer,
                task=task,
            )

            metrics = evaluator.evaluate(test_dataset)

            results.append({
                "model": model_name,
                **metrics,
            })

        df = pd.DataFrame(results)

        # Save comparison
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        csv_path = self.output_dir / f"model_comparison_{timestamp}.csv"
        df.to_csv(csv_path, index=False)

        logger.info(f"Saved model comparison to {csv_path}")

        return df
