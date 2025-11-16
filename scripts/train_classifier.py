#!/usr/bin/env python3
"""
Train a classification model for article categorization.

Usage:
    python scripts/train_classifier.py --config configs/classification.yaml --data datasets/processed/labeled_articles.json
"""

import argparse
import logging
from src.training import FineTuner
from src.data import DataLoader, DataProcessor
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train classification model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--output", type=str, default="checkpoints/classifier-v1")
    parser.add_argument("--wandb", action="store_true")

    args = parser.parse_args()

    setup_logging(level="INFO", log_file="logs/train_classifier.log")

    logger.info("Starting classification model training")

    # Load and process data
    dataset = DataLoader.from_json(args.data)
    processor = DataProcessor()
    dataset = processor.process(dataset)

    splits = DataLoader.split_dataset(dataset)

    # Train
    tuner = FineTuner(
        model_name="bert-base-uncased",
        task="classification",
        config=args.config,
        use_wandb=args.wandb,
    )

    tuner.train(
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        output_dir=args.output,
    )

    logger.info(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
