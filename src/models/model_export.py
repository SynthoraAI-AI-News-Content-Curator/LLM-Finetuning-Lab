"""Model export utilities for production deployment."""

import logging
from pathlib import Path
from typing import Optional, Dict, Any

import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


class ModelExporter:
    """
    Export fine-tuned models for production deployment.

    Supports:
    - ONNX format
    - TorchScript
    - Quantization
    - Optimization

    Example:
        >>> exporter = ModelExporter()
        >>> exporter.export_to_onnx(
        ...     model_path="checkpoints/summarizer-v1",
        ...     output_path="exports/summarizer.onnx"
        ... )
    """

    @staticmethod
    def export_to_onnx(
        model_path: str,
        output_path: str,
        opset_version: int = 14,
        quantize: bool = False,
    ):
        """
        Export model to ONNX format.

        Args:
            model_path: Path to trained model
            output_path: Output path for ONNX model
            opset_version: ONNX opset version
            quantize: Whether to quantize the model
        """
        logger.info(f"Exporting model to ONNX: {model_path} -> {output_path}")

        try:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTOptimizer
            from optimum.onnxruntime.configuration import OptimizationConfig
        except ImportError:
            raise ImportError("optimum[onnxruntime] required. Install with: pip install optimum[onnxruntime]")

        # Convert to ONNX
        ort_model = ORTModelForSeq2SeqLM.from_pretrained(model_path, export=True)

        # Optimize
        optimizer = ORTOptimizer.from_pretrained(ort_model)
        optimization_config = OptimizationConfig(optimization_level=2)
        optimizer.optimize(save_dir=output_path, optimization_config=optimization_config)

        logger.info(f"Model exported to ONNX: {output_path}")

    @staticmethod
    def export_to_torchscript(
        model_path: str,
        output_path: str,
        quantize: bool = False,
    ):
        """
        Export model to TorchScript.

        Args:
            model_path: Path to trained model
            output_path: Output path for TorchScript model
            quantize: Whether to quantize the model
        """
        logger.info(f"Exporting model to TorchScript: {model_path} -> {output_path}")

        # Load model
        model = AutoModel.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Create example input
        example_text = "This is an example article for tracing."
        inputs = tokenizer(example_text, return_tensors="pt")

        # Trace model
        model.eval()
        with torch.no_grad():
            traced_model = torch.jit.trace(model, (inputs["input_ids"], inputs["attention_mask"]))

        # Quantize if requested
        if quantize:
            logger.info("Applying dynamic quantization")
            traced_model = torch.quantization.quantize_dynamic(
                traced_model,
                {torch.nn.Linear},
                dtype=torch.qint8,
            )

        # Save
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        traced_model.save(output_path)

        logger.info(f"Model exported to TorchScript: {output_path}")

    @staticmethod
    def quantize_model(
        model_path: str,
        output_path: str,
        bits: int = 8,
    ):
        """
        Quantize model for efficient deployment.

        Args:
            model_path: Path to trained model
            output_path: Output path
            bits: Quantization bits (4 or 8)
        """
        logger.info(f"Quantizing model to {bits}-bit: {model_path}")

        if bits not in [4, 8]:
            raise ValueError("bits must be 4 or 8")

        try:
            from transformers import BitsAndBytesConfig
        except ImportError:
            raise ImportError("bitsandbytes required. Install with: pip install bitsandbytes")

        # Load model with quantization
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=(bits == 8),
            load_in_4bit=(bits == 4),
        )

        model = AutoModel.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto",
        )

        # Save quantized model
        model.save_pretrained(output_path)

        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.save_pretrained(output_path)

        logger.info(f"Quantized model saved to {output_path}")

    @staticmethod
    def export_for_synthoraai(
        model_path: str,
        output_path: str,
        format: str = "onnx",
        quantize: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Export model specifically for SynthoraAI integration.

        Args:
            model_path: Path to trained model
            output_path: Output directory
            format: Export format (onnx, torchscript)
            quantize: Whether to quantize
            metadata: Additional metadata to save
        """
        logger.info(f"Exporting model for SynthoraAI: {format}")

        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Export based on format
        if format == "onnx":
            ModelExporter.export_to_onnx(
                model_path,
                str(output_dir / "model.onnx"),
                quantize=quantize,
            )
        elif format == "torchscript":
            ModelExporter.export_to_torchscript(
                model_path,
                str(output_dir / "model.pt"),
                quantize=quantize,
            )
        else:
            raise ValueError(f"Unsupported format: {format}")

        # Copy tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.save_pretrained(output_dir)

        # Save metadata
        if metadata:
            import json
            with open(output_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)

        logger.info(f"Model exported for SynthoraAI to {output_dir}")
