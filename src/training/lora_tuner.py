"""
LoRA (Low-Rank Adaptation) fine-tuning implementation.
"""

import logging
from typing import Dict, Any, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset

logger = logging.getLogger(__name__)


class LoRAFineTuner:
    """
    LoRA-based fine-tuning for efficient parameter adaptation.

    LoRA enables fine-tuning of large language models with significantly
    fewer trainable parameters, reducing memory requirements and training time.

    Example:
        >>> tuner = LoRAFineTuner(
        ...     model_name="meta-llama/Llama-2-7b-hf",
        ...     lora_r=8,
        ...     lora_alpha=16
        ... )
        >>> tuner.train(dataset)
    """

    def __init__(
        self,
        model_name: str,
        task_type: str = "CAUSAL_LM",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[list] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize LoRA fine-tuner.

        Args:
            model_name: Hugging Face model identifier
            task_type: Task type (CAUSAL_LM, SEQ_2_SEQ_LM, etc.)
            lora_r: LoRA attention dimension
            lora_alpha: LoRA scaling factor
            lora_dropout: Dropout probability for LoRA layers
            target_modules: Target modules for LoRA (auto-detected if None)
            device: Device to use
        """
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout

        # Set device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Initializing LoRA fine-tuner for {model_name}")
        logger.info(f"LoRA config: r={lora_r}, alpha={lora_alpha}, dropout={lora_dropout}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )

        # Configure LoRA
        task_type_map = {
            "CAUSAL_LM": TaskType.CAUSAL_LM,
            "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
        }

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=target_modules or ["q_proj", "v_proj"],
            lora_dropout=lora_dropout,
            bias="none",
            task_type=task_type_map.get(task_type, TaskType.CAUSAL_LM),
        )

        # Apply LoRA to model
        self.model = get_peft_model(self.base_model, lora_config)
        self.model.print_trainable_parameters()

    def preprocess_data(
        self,
        dataset: Dataset,
        max_length: int = 512,
    ) -> Dataset:
        """Preprocess dataset for training."""
        def preprocess_function(examples):
            # Combine input and output for causal LM
            if "content" in examples and "summary" in examples:
                texts = [
                    f"Summarize the following article:\n\n{content}\n\nSummary: {summary}"
                    for content, summary in zip(examples["content"], examples["summary"])
                ]
            else:
                texts = examples.get("text", examples.get("content", []))

            model_inputs = self.tokenizer(
                texts,
                max_length=max_length,
                truncation=True,
                padding="max_length",
            )

            model_inputs["labels"] = model_inputs["input_ids"].copy()
            return model_inputs

        return dataset.map(preprocess_function, batched=True)

    def train(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        output_dir: str = "checkpoints/lora-finetuned",
    ) -> Dict[str, Any]:
        """
        Train the model with LoRA.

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
        logger.info(f"Starting LoRA training for {epochs} epochs")

        # Preprocess datasets
        train_dataset = self.preprocess_data(train_dataset)
        if eval_dataset:
            eval_dataset = self.preprocess_data(eval_dataset)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=100,
            logging_steps=50,
            save_steps=500,
            eval_steps=500 if eval_dataset else None,
            evaluation_strategy="steps" if eval_dataset else "no",
            save_total_limit=3,
            fp16=torch.cuda.is_available(),
            gradient_accumulation_steps=4,
            optim="paged_adamw_32bit",
        )

        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
        )

        # Train
        train_result = trainer.train()

        # Save model
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        logger.info(f"LoRA training completed. Model saved to {output_dir}")

        return train_result.metrics

    def generate(
        self,
        prompt: str,
        max_length: int = 200,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Generate text with the fine-tuned model."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    @classmethod
    def load(cls, model_path: str, base_model_name: str) -> "LoRAFineTuner":
        """Load a LoRA fine-tuned model."""
        tuner = cls.__new__(cls)
        tuner.model_name = base_model_name
        tuner.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load tokenizer
        tuner.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )

        # Load LoRA weights
        tuner.model = PeftModel.from_pretrained(base_model, model_path)
        tuner.base_model = base_model

        logger.info(f"LoRA model loaded from {model_path}")

        return tuner
