"""Distributed training implementation."""

import logging
from typing import Dict, Any, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Trainer, TrainingArguments
from datasets import Dataset

logger = logging.getLogger(__name__)


class DistributedTrainer:
    """
    Distributed training for multi-GPU setups.

    Example:
        >>> # Launch with torchrun
        >>> # torchrun --nproc_per_node=4 train.py
        >>> trainer = DistributedTrainer(
        ...     model_name="google/flan-t5-large",
        ...     task="summarization"
        ... )
        >>> trainer.train(dataset)
    """

    def __init__(
        self,
        model_name: str,
        task: str = "summarization",
        local_rank: int = -1,
    ):
        """
        Initialize distributed trainer.

        Args:
            model_name: Hugging Face model identifier
            task: Task type
            local_rank: Local rank for distributed training
        """
        self.model_name = model_name
        self.task = task
        self.local_rank = local_rank

        # Initialize distributed training
        if local_rank != -1:
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            self.device = torch.device("cuda", local_rank)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        if local_rank != -1:
            self.model = DDP(
                self.model.to(self.device),
                device_ids=[local_rank],
                output_device=local_rank,
            )
        else:
            self.model.to(self.device)

        logger.info(f"Initialized distributed trainer on device: {self.device}")

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        epochs: int = 3,
        batch_size: int = 8,
        learning_rate: float = 5e-5,
        output_dir: str = "checkpoints/distributed",
    ) -> Dict[str, Any]:
        """Train the model in distributed mode."""
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=500,
            logging_steps=100,
            save_steps=500,
            evaluation_strategy="steps" if eval_dataset else "no",
            local_rank=self.local_rank,
            fp16=True,
            gradient_accumulation_steps=2,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
        )

        train_result = trainer.train()

        if self.local_rank in [-1, 0]:
            trainer.save_model(output_dir)
            logger.info(f"Model saved to {output_dir}")

        return train_result.metrics
