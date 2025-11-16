#!/usr/bin/env python3
"""
Export model for production deployment.

Usage:
    python scripts/export.py --model checkpoints/summarizer-v1 --output exports/summarizer --format onnx
"""

import argparse
import logging
from src.models import ModelExporter
from src.utils import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Export model")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "torchscript"])
    parser.add_argument("--quantize", action="store_true")

    args = parser.parse_args()

    setup_logging(level="INFO")

    logger.info(f"Exporting model to {args.format}")

    exporter = ModelExporter()

    if args.format == "onnx":
        exporter.export_to_onnx(
            model_path=args.model,
            output_path=args.output,
            quantize=args.quantize,
        )
    else:
        exporter.export_to_torchscript(
            model_path=args.model,
            output_path=args.output,
            quantize=args.quantize,
        )

    logger.info(f"Model exported to {args.output}")


if __name__ == "__main__":
    main()
