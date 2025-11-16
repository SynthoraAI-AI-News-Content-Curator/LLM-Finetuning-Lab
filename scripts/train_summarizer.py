#!/usr/bin/env python3
"""
Train a summarization model for SynthoraAI.

Usage:
    python scripts/train_summarizer.py --config configs/summarization.yaml
"""

import argparse
import logging
from pathlib import Path

from src.training import FineTuner
from src.data import DataLoader, DataProcessor
from src.utils import setup_logging, load_config

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train summarization model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--data", type=str, required=True, help="Path to training data")
    parser.add_argument("--output", type=str, default="checkpoints/summarizer-v1", help="Output directory")
    parser.add_argument("--wandb", action="store_true", help="Use Weights & Biases logging")
    parser.add_argument("--eval-data", type=str, help="Path to evaluation data (optional)")

    args = parser.parse_args()

    # Setup logging
    setup_logging(level="INFO", log_file="logs/train_summarizer.log")

    logger.info("Starting summarization model training")
    logger.info(f"Config: {args.config}")
    logger.info(f"Data: {args.data}")
    logger.info(f"Output: {args.output}")

    # Load configuration
    config_path = args.config
    logger.info(f"Loading configuration from {config_path}")

    # Load dataset
    logger.info(f"Loading dataset from {args.data}")
    if args.data.endswith(".json"):
        dataset = DataLoader.from_json(args.data)
    else:
        raise ValueError(f"Unsupported data format: {args.data}")

    # Process dataset
    logger.info("Processing dataset")
    processor = DataProcessor(
        clean_text=True,
        remove_duplicates=True,
        min_length=100,
        max_length=5000,
    )
    dataset = processor.process(dataset, content_column="content", summary_column="summary")

    # Split dataset
    logger.info("Splitting dataset")
    splits = DataLoader.split_dataset(dataset, train_size=0.8, val_size=0.1, test_size=0.1)

    train_dataset = splits["train"]
    val_dataset = splits["validation"]

    logger.info(f"Train size: {len(train_dataset)}")
    logger.info(f"Validation size: {len(val_dataset)}")

    # Initialize fine-tuner
    logger.info("Initializing fine-tuner")
    tuner = FineTuner(
        model_name="google/flan-t5-base",
        task="summarization",
        config=config_path,
        use_wandb=args.wandb,
    )

    # Train
    logger.info("Starting training")
    metrics = tuner.train(
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        output_dir=args.output,
    )

    logger.info("Training completed!")
    logger.info(f"Training metrics: {metrics}")

    # Evaluate
    logger.info("Evaluating model")
    eval_results = tuner.evaluate(val_dataset)
    logger.info(f"Evaluation results: {eval_results}")

    logger.info(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
