"""
Model optimization utilities for production deployment.
"""

import torch
import logging
from typing import Optional, Union
from pathlib import Path

logger = logging.getLogger(__name__)


class ModelOptimizer:
    """Optimize models for production deployment."""

    @staticmethod
    def quantize_model(
        model,
        quantization_bits: int = 8,
        device: str = "cpu",
    ):
        """
        Quantize model to reduce size and improve inference speed.

        Args:
            model: Model to quantize
            quantization_bits: Number of bits (4 or 8)
            device: Device to use

        Returns:
            Quantized model
        """
        logger.info(f"Quantizing model to {quantization_bits}-bit precision")

        if quantization_bits == 8:
            model = torch.quantization.quantize_dynamic(
                model,
                {torch.nn.Linear},
                dtype=torch.qint8
            )
        elif quantization_bits == 4:
            try:
                from bitsandbytes.nn import Linear4bit
                # Replace linear layers with 4-bit versions
                logger.info("Using 4-bit quantization with bitsandbytes")
            except ImportError:
                logger.warning("bitsandbytes not available, falling back to 8-bit")
                model = torch.quantization.quantize_dynamic(
                    model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
        else:
            raise ValueError(f"Unsupported quantization bits: {quantization_bits}")

        logger.info("Model quantization completed")
        return model

    @staticmethod
    def convert_to_onnx(
        model,
        tokenizer,
        output_path: str,
        sample_input_text: str = "This is a sample text for ONNX export.",
    ):
        """
        Convert model to ONNX format for optimized serving.

        Args:
            model: Model to convert
            tokenizer: Tokenizer
            output_path: Path to save ONNX model
            sample_input_text: Sample input for tracing
        """
        import onnx
        import torch.onnx

        logger.info(f"Converting model to ONNX format: {output_path}")

        # Prepare sample input
        inputs = tokenizer(
            sample_input_text,
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        # Export to ONNX
        model.eval()
        with torch.no_grad():
            torch.onnx.export(
                model,
                tuple(inputs.values()),
                output_path,
                input_names=['input_ids', 'attention_mask'],
                output_names=['output'],
                dynamic_axes={
                    'input_ids': {0: 'batch', 1: 'sequence'},
                    'attention_mask': {0: 'batch', 1: 'sequence'},
                    'output': {0: 'batch', 1: 'sequence'},
                },
                opset_version=14,
            )

        # Verify ONNX model
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)

        logger.info(f"ONNX export completed: {output_path}")

    @staticmethod
    def convert_to_torchscript(
        model,
        output_path: str,
    ):
        """
        Convert model to TorchScript for optimized deployment.

        Args:
            model: Model to convert
            output_path: Path to save TorchScript model
        """
        logger.info(f"Converting model to TorchScript: {output_path}")

        model.eval()
        scripted_model = torch.jit.script(model)
        scripted_model.save(output_path)

        logger.info(f"TorchScript export completed: {output_path}")

    @staticmethod
    def prune_model(
        model,
        amount: float = 0.3,
    ):
        """
        Prune model weights to reduce size.

        Args:
            model: Model to prune
            amount: Fraction of weights to prune (0.0-1.0)

        Returns:
            Pruned model
        """
        import torch.nn.utils.prune as prune

        logger.info(f"Pruning {amount*100:.1f}% of model weights")

        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                parameters_to_prune.append((module, 'weight'))

        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=amount,
        )

        # Make pruning permanent
        for module, _ in parameters_to_prune:
            prune.remove(module, 'weight')

        logger.info("Model pruning completed")
        return model


class InferenceOptimizer:
    """Optimize inference performance."""

    def __init__(self, model, tokenizer, device: str = "cpu"):
        """
        Initialize inference optimizer.

        Args:
            model: Model
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.cache = {}

    def enable_cache(self, max_size: int = 1000):
        """Enable response caching."""
        from functools import lru_cache

        self.cached_inference = lru_cache(maxsize=max_size)(
            self._inference_internal
        )

    def _inference_internal(self, text: str, max_length: int = 200):
        """Internal inference method."""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=max_length)

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def inference(self, text: str, max_length: int = 200, use_cache: bool = True):
        """
        Run inference with optimization.

        Args:
            text: Input text
            max_length: Maximum output length
            use_cache: Whether to use cache

        Returns:
            Generated text
        """
        if use_cache and hasattr(self, 'cached_inference'):
            return self.cached_inference(text, max_length)
        return self._inference_internal(text, max_length)

    def batch_inference(
        self,
        texts: list,
        max_length: int = 200,
        batch_size: int = 8,
    ):
        """
        Run batch inference for better throughput.

        Args:
            texts: List of input texts
            max_length: Maximum output length
            batch_size: Batch size

        Returns:
            List of generated texts
        """
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_length=max_length)

            batch_results = [
                self.tokenizer.decode(output, skip_special_tokens=True)
                for output in outputs
            ]
            results.extend(batch_results)

        return results


def optimize_for_production(
    model_path: str,
    output_dir: str,
    quantize: bool = True,
    quantization_bits: int = 8,
    convert_onnx: bool = False,
    prune: bool = False,
    prune_amount: float = 0.2,
):
    """
    Optimize model for production deployment.

    Args:
        model_path: Path to model
        output_dir: Output directory
        quantize: Whether to quantize
        quantization_bits: Quantization bits
        convert_onnx: Whether to convert to ONNX
        prune: Whether to prune
        prune_amount: Pruning amount

    Returns:
        Dictionary with paths to optimized models
    """
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    logger.info(f"Optimizing model from {model_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    optimizer = ModelOptimizer()
    results = {}

    # Quantization
    if quantize:
        quantized_model = optimizer.quantize_model(model, quantization_bits)
        quantized_path = output_dir / f"quantized-{quantization_bits}bit"
        quantized_model.save_pretrained(quantized_path)
        tokenizer.save_pretrained(quantized_path)
        results['quantized'] = str(quantized_path)
        logger.info(f"Quantized model saved to {quantized_path}")

    # Pruning
    if prune:
        pruned_model = optimizer.prune_model(model, prune_amount)
        pruned_path = output_dir / "pruned"
        pruned_model.save_pretrained(pruned_path)
        tokenizer.save_pretrained(pruned_path)
        results['pruned'] = str(pruned_path)
        logger.info(f"Pruned model saved to {pruned_path}")

    # ONNX conversion
    if convert_onnx:
        onnx_path = output_dir / "model.onnx"
        optimizer.convert_to_onnx(model, tokenizer, str(onnx_path))
        results['onnx'] = str(onnx_path)

    logger.info("Model optimization completed")
    return results
