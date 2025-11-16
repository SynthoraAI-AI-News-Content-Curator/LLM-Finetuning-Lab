"""
Fine-tuning implementation for LLMs.
"""

import os
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

import torch
import yaml
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from datasets import Dataset
import wandb

from .trainer_config import TrainerConfig

logger = logging.getLogger(__name__)


class FineTuner:
    """
    Main fine-tuning class for LLMs.

    Supports various tasks including:
    - Summarization
    - Classification
    - Question Answering
    - Bias Detection

    Example:
        >>> tuner = FineTuner(
        ...     model_name="google/flan-t5-base",
        ...     task="summarization",
        ...     config="configs/summarization.yaml"
        ... )
        >>> tuner.train(dataset, epochs=3)
        >>> results = tuner.evaluate()
    """

    SUPPORTED_TASKS = ["summarization", "classification", "qa", "bias_detection"]

    def __init__(
        self,
        model_name: str,
        task: str = "summarization",
        config: Optional[str] = None,
        device: Optional[str] = None,
        use_wandb: bool = False,
    ):
        """
        Initialize the fine-tuner.

        Args:
            model_name: Hugging Face model identifier
            task: Task type (summarization, classification, qa, bias_detection)
            config: Path to YAML configuration file
            device: Device to use (cuda, cpu, mps)
            use_wandb: Whether to use Weights & Biases logging
        """
        if task not in self.SUPPORTED_TASKS:
            raise ValueError(f"Task must be one of {self.SUPPORTED_TASKS}")

        self.model_name = model_name
        self.task = task
        self.use_wandb = use_wandb

        # Load configuration
        if config:
            self.config = TrainerConfig.from_yaml(config)
        else:
            self.config = TrainerConfig()

        # Set device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Initializing FineTuner for task: {task}")
        logger.info(f"Using device: {self.device}")
        logger.info(f"Model: {model_name}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Load model based on task
        self.model = self._load_model()
        self.model.to(self.device)

        # Initialize W&B if enabled
        if self.use_wandb:
            wandb.init(
                project="synthoraai-finetuning",
                config=self.config.to_dict(),
                name=f"{task}-{model_name.split('/')[-1]}",
            )

    def _load_model(self):
        """Load the appropriate model based on task."""
        if self.task == "summarization":
            return AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        elif self.task in ["classification", "bias_detection"]:
            num_labels = self.config.data.get("num_labels", 2)
            return AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=num_labels
            )
        else:
            return AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def preprocess_data(
        self,
        dataset: Dataset,
        max_source_length: Optional[int] = None,
        max_target_length: Optional[int] = None,
    ) -> Dataset:
        """
        Preprocess dataset for training.

        Args:
            dataset: Input dataset
            max_source_length: Maximum source sequence length
            max_target_length: Maximum target sequence length

        Returns:
            Preprocessed dataset
        """
        max_source_length = max_source_length or self.config.data.get("max_source_length", 1024)
        max_target_length = max_target_length or self.config.data.get("max_target_length", 200)

        def preprocess_function(examples):
            if self.task == "summarization":
                inputs = examples["content"]
                targets = examples["summary"]

                model_inputs = self.tokenizer(
                    inputs,
                    max_length=max_source_length,
                    truncation=True,
                    padding="max_length",
                )

                labels = self.tokenizer(
                    targets,
                    max_length=max_target_length,
                    truncation=True,
                    padding="max_length",
                )

                model_inputs["labels"] = labels["input_ids"]
                return model_inputs

            elif self.task == "classification":
                model_inputs = self.tokenizer(
                    examples["content"],
                    max_length=max_source_length,
                    truncation=True,
                    padding="max_length",
                )
                model_inputs["labels"] = examples["label"]
                return model_inputs

        return dataset.map(preprocess_function, batched=True)

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        output_dir: str = "checkpoints/finetuned-model",
    ) -> Dict[str, Any]:
        """
        Train the model.

        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset (optional)
            epochs: Number of training epochs
            batch_size: Training batch size
            learning_rate: Learning rate
            output_dir: Directory to save checkpoints

        Returns:
            Training metrics
        """
        # Get training parameters
        epochs = epochs or self.config.training.get("epochs", 3)
        batch_size = batch_size or self.config.training.get("batch_size", 8)
        learning_rate = learning_rate or self.config.training.get("learning_rate", 5e-5)

        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Batch size: {batch_size}, Learning rate: {learning_rate}")

        # Preprocess datasets
        train_dataset = self.preprocess_data(train_dataset)
        if eval_dataset:
            eval_dataset = self.preprocess_data(eval_dataset)

        # Define training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=self.config.training.get("warmup_steps", 500),
            weight_decay=self.config.training.get("weight_decay", 0.01),
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            save_steps=500,
            eval_steps=500 if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            save_total_limit=3,
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_loss" if eval_dataset else None,
            report_to="wandb" if self.use_wandb else "none",
            fp16=torch.cuda.is_available(),
        )

        # Data collator
        data_collator = DataCollatorForSeq2Seq(
            self.tokenizer,
            model=self.model,
            padding=True,
        ) if self.task == "summarization" else None

        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )

        # Train
        train_result = trainer.train()

        # Save model
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        logger.info(f"Training completed. Model saved to {output_dir}")

        return train_result.metrics

    def evaluate(
        self,
        eval_dataset: Dataset,
        batch_size: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Evaluate the model.

        Args:
            eval_dataset: Evaluation dataset
            batch_size: Evaluation batch size

        Returns:
            Evaluation metrics
        """
        from src.evaluation import Evaluator

        evaluator = Evaluator(
            model=self.model,
            tokenizer=self.tokenizer,
            task=self.task,
            device=self.device,
        )

        return evaluator.evaluate(eval_dataset, batch_size=batch_size)

    def save(self, output_dir: str):
        """Save the model and tokenizer."""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        # Save config
        config_path = Path(output_dir) / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(self.config.to_dict(), f)

        logger.info(f"Model saved to {output_dir}")

    @classmethod
    def load(cls, model_path: str, task: str = "summarization") -> "FineTuner":
        """Load a fine-tuned model."""
        config_path = Path(model_path) / "config.yaml"
        if config_path.exists():
            with open(config_path) as f:
                config_dict = yaml.safe_load(f)
            config = TrainerConfig.from_dict(config_dict)
        else:
            config = None

        tuner = cls(
            model_name=model_path,
            task=task,
            config=None,
        )

        if config:
            tuner.config = config

        return tuner
