#!/usr/bin/env python3
"""
Evaluate a fine-tuned model.

Usage:
    python scripts/evaluate.py --model checkpoints/summarizer-v1 --test-data datasets/processed/test.json
"""

import argparse
import json
import logging
from pathlib import Path

from src.training import FineTuner
from src.data import DataLoader
from src.evaluation import BenchmarkRunner
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--model", type=str, required=True, help="Path to model")
    parser.add_argument("--task", type=str, default="summarization", help="Task type")
    parser.add_argument("--test-data", type=str, required=True, help="Path to test data")
    parser.add_argument("--output", type=str, default="outputs/eval_results.json", help="Output file")
    parser.add_argument("--metrics", nargs="+", default=["rouge", "bleu"], help="Metrics to compute")

    args = parser.parse_args()

    setup_logging(level="INFO")

    logger.info(f"Evaluating model: {args.model}")
    logger.info(f"Task: {args.task}")

    # Load model
    logger.info("Loading model")
    tuner = FineTuner.load(args.model, task=args.task)

    # Load test data
    logger.info(f"Loading test data from {args.test_data}")
    test_dataset = DataLoader.from_json(args.test_data)

    # Evaluate
    logger.info("Running evaluation")
    results = tuner.evaluate(test_dataset, metrics=args.metrics)

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results saved to {output_path}")
    logger.info(f"Evaluation results: {results}")


if __name__ == "__main__":
    main()
