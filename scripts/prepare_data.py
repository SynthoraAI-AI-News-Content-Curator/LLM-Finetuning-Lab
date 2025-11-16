#!/usr/bin/env python3
"""
Prepare training data from SynthoraAI API.

Usage:
    python scripts/prepare_data.py --task summarization --limit 5000 --output datasets/processed/gov_articles.json
"""

import argparse
import logging
from src.data import DatasetBuilder, DataLoader
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--task", type=str, default="summarization", choices=["summarization", "classification", "qa"])
    parser.add_argument("--api-url", type=str, default="https://ai-content-curator-backend.vercel.app")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", type=str, required=True)

    args = parser.parse_args()

    setup_logging(level="INFO")

    logger.info(f"Building {args.task} dataset")

    # Build dataset
    builder = DatasetBuilder(api_url=args.api_url)

    if args.task == "summarization":
        dataset = builder.build_summarization_dataset(limit=args.limit)
    elif args.task == "classification":
        dataset = builder.build_classification_dataset(limit=args.limit)
    else:
        dataset = builder.build_qa_dataset(limit=args.limit)

    # Save
    logger.info(f"Saving dataset to {args.output}")
    DataLoader.save_dataset(dataset, args.output, format="json")

    logger.info(f"Dataset saved: {len(dataset)} examples")


if __name__ == "__main__":
    main()
