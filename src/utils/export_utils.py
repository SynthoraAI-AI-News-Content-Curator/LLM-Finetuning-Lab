"""Export utilities for model deployment."""

import logging
from pathlib import Path
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)


def export_for_synthoraai(
    model_path: str,
    output_path: str,
    format: str = "onnx",
    quantize: bool = True,
    metadata: Optional[Dict[str, Any]] = None,
):
    """
    Export model for SynthoraAI integration.

    Args:
        model_path: Path to trained model
        output_path: Output directory
        format: Export format
        quantize: Whether to quantize
        metadata: Additional metadata
    """
    from src.models import ModelExporter

    exporter = ModelExporter()
    exporter.export_for_synthoraai(
        model_path=model_path,
        output_path=output_path,
        format=format,
        quantize=quantize,
        metadata=metadata,
    )
