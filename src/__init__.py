"""
LLM Fine-Tuning Lab for SynthoraAI
===================================

A comprehensive library for fine-tuning large language models
for government article summarization and content analysis.
"""

__version__ = "1.0.0"
__author__ = "SynthoraAI Team"
__license__ = "MIT"

from src.training import FineTuner, LoRAFineTuner, DistributedTrainer
from src.evaluation import Evaluator, BenchmarkRunner
from src.data import DataLoader, DataProcessor
from src.models import SummarizationModel, ClassificationModel, BiasDetector

__all__ = [
    "FineTuner",
    "LoRAFineTuner",
    "DistributedTrainer",
    "Evaluator",
    "BenchmarkRunner",
    "DataLoader",
    "DataProcessor",
    "SummarizationModel",
    "ClassificationModel",
    "BiasDetector",
]
