"""
Basic usage example for LLM Fine-Tuning Lab.

This script demonstrates:
1. Loading data
2. Training a summarization model
3. Evaluating the model
4. Generating summaries
"""

from src.training import FineTuner
from src.data import DataLoader, DataProcessor
from src.utils import setup_logging

# Setup logging
setup_logging(level="INFO")

def main():
    print("=== LLM Fine-Tuning Lab - Basic Usage ===\n")

    # Step 1: Load and prepare data
    print("Step 1: Loading data...")

    # Example: Create sample dataset
    from datasets import Dataset

    sample_data = {
        "content": [
            "The government announced new healthcare initiatives today. "
            "The program aims to provide better access to medical services "
            "for underserved communities across the nation.",

            "Economic indicators show positive growth in the technology sector. "
            "Experts predict continued expansion through the next quarter "
            "as investment in AI and cloud computing increases.",
        ],
        "summary": [
            "Government launches healthcare program for underserved communities.",
            "Technology sector shows strong growth with AI investment.",
        ],
    }

    dataset = Dataset.from_dict(sample_data)

    # Process data
    print("Step 2: Processing data...")
    processor = DataProcessor(clean_text=True)
    dataset = processor.process(dataset)

    # Split dataset
    splits = DataLoader.split_dataset(dataset, train_size=0.8, val_size=0.2, test_size=0.0)

    # Step 2: Initialize and train model
    print("\nStep 3: Training model...")
    print("Note: Using a small model for demonstration. Training may take a few minutes.\n")

    tuner = FineTuner(
        model_name="google/flan-t5-small",  # Small model for quick demo
        task="summarization",
        use_wandb=False,
    )

    # Train (just 1 epoch for demo)
    metrics = tuner.train(
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        epochs=1,
        batch_size=2,
        output_dir="checkpoints/demo-model",
    )

    print(f"\nTraining completed! Metrics: {metrics}")

    # Step 3: Generate summary
    print("\nStep 4: Generating summary...")

    test_article = """
    The Department of Education released new guidelines for remote learning.
    The comprehensive framework addresses technology access, teacher training,
    and student engagement strategies. Officials emphasize the importance of
    equitable access to digital resources for all students.
    """

    summary = tuner.model.summarize(test_article.strip(), max_length=100)

    print("\nOriginal Article:")
    print(test_article)
    print("\nGenerated Summary:")
    print(summary)

    # Step 4: Evaluate
    print("\nStep 5: Evaluating model...")
    eval_results = tuner.evaluate(splits["validation"])
    print(f"Evaluation results: {eval_results}")

    print("\n=== Demo completed successfully! ===")
    print("\nNext steps:")
    print("- Train on a larger dataset")
    print("- Use a larger model (flan-t5-base or flan-t5-large)")
    print("- Experiment with different hyperparameters")
    print("- Export model for production use")


if __name__ == "__main__":
    main()
