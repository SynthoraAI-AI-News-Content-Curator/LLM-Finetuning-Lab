"""Data loading utilities."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

from datasets import Dataset, DatasetDict, load_dataset
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Data loader for various formats.

    Supports:
    - JSON/JSONL files
    - CSV files
    - Hugging Face datasets
    - MongoDB collections
    - Custom formats

    Example:
        >>> # Load from JSON
        >>> dataset = DataLoader.from_json("data.json")
        >>>
        >>> # Load from MongoDB
        >>> dataset = DataLoader.from_mongodb(
        ...     uri="mongodb://localhost:27017",
        ...     database="synthoraai",
        ...     collection="articles"
        ... )
    """

    @staticmethod
    def from_json(
        path: str,
        split: Optional[str] = None,
    ) -> Union[Dataset, DatasetDict]:
        """
        Load dataset from JSON or JSONL file.

        Args:
            path: Path to JSON file
            split: Optional split name

        Returns:
            Dataset or DatasetDict
        """
        logger.info(f"Loading dataset from {path}")

        path_obj = Path(path)
        if not path_obj.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Read JSON
        with open(path) as f:
            if path.endswith(".jsonl"):
                data = [json.loads(line) for line in f]
            else:
                data = json.load(f)

        # Convert to dataset
        if isinstance(data, list):
            dataset = Dataset.from_list(data)
        else:
            dataset = Dataset.from_dict(data)

        logger.info(f"Loaded {len(dataset)} examples")

        return dataset

    @staticmethod
    def from_csv(
        path: str,
        text_column: str = "content",
        label_column: Optional[str] = None,
    ) -> Dataset:
        """Load dataset from CSV file."""
        logger.info(f"Loading dataset from CSV: {path}")

        df = pd.read_csv(path)

        # Rename columns if needed
        columns = {text_column: "content"}
        if label_column:
            columns[label_column] = "label"

        df = df.rename(columns=columns)

        dataset = Dataset.from_pandas(df)
        logger.info(f"Loaded {len(dataset)} examples from CSV")

        return dataset

    @staticmethod
    def from_huggingface(
        dataset_name: str,
        split: Optional[str] = None,
        subset: Optional[str] = None,
    ) -> Union[Dataset, DatasetDict]:
        """Load dataset from Hugging Face Hub."""
        logger.info(f"Loading dataset from Hugging Face: {dataset_name}")

        dataset = load_dataset(dataset_name, subset, split=split)
        logger.info(f"Loaded dataset: {dataset}")

        return dataset

    @staticmethod
    def from_mongodb(
        uri: str,
        database: str,
        collection: str,
        query: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
    ) -> Dataset:
        """
        Load dataset from MongoDB.

        Args:
            uri: MongoDB connection URI
            database: Database name
            collection: Collection name
            query: Query filter (optional)
            limit: Maximum number of documents to load

        Returns:
            Dataset
        """
        logger.info(f"Loading data from MongoDB: {database}.{collection}")

        try:
            from pymongo import MongoClient
        except ImportError:
            raise ImportError("pymongo is required. Install with: pip install pymongo")

        client = MongoClient(uri)
        db = client[database]
        coll = db[collection]

        # Query documents
        query = query or {}
        cursor = coll.find(query)
        if limit:
            cursor = cursor.limit(limit)

        # Convert to list
        documents = list(cursor)

        # Remove MongoDB _id if present
        for doc in documents:
            if "_id" in doc:
                doc["id"] = str(doc.pop("_id"))

        dataset = Dataset.from_list(documents)
        logger.info(f"Loaded {len(dataset)} documents from MongoDB")

        client.close()

        return dataset

    @staticmethod
    def split_dataset(
        dataset: Dataset,
        train_size: float = 0.8,
        val_size: float = 0.1,
        test_size: float = 0.1,
        seed: int = 42,
    ) -> DatasetDict:
        """
        Split dataset into train/val/test splits.

        Args:
            dataset: Input dataset
            train_size: Training set proportion
            val_size: Validation set proportion
            test_size: Test set proportion
            seed: Random seed

        Returns:
            DatasetDict with train/val/test splits
        """
        assert abs(train_size + val_size + test_size - 1.0) < 1e-6, \
            "Split sizes must sum to 1.0"

        # First split: train vs (val + test)
        train_val_test = dataset.train_test_split(
            test_size=val_size + test_size,
            seed=seed,
        )

        # Second split: val vs test
        if test_size > 0:
            val_test = train_val_test["test"].train_test_split(
                test_size=test_size / (val_size + test_size),
                seed=seed,
            )

            return DatasetDict({
                "train": train_val_test["train"],
                "validation": val_test["train"],
                "test": val_test["test"],
            })
        else:
            return DatasetDict({
                "train": train_val_test["train"],
                "validation": train_val_test["test"],
            })

    @staticmethod
    def save_dataset(
        dataset: Union[Dataset, DatasetDict],
        output_path: str,
        format: str = "json",
    ):
        """
        Save dataset to disk.

        Args:
            dataset: Dataset to save
            output_path: Output path
            format: Output format (json, csv, parquet)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "json":
            if isinstance(dataset, DatasetDict):
                for split_name, split_dataset in dataset.items():
                    split_path = output_path.parent / f"{output_path.stem}_{split_name}.json"
                    split_dataset.to_json(split_path)
            else:
                dataset.to_json(output_path)

        elif format == "csv":
            if isinstance(dataset, DatasetDict):
                for split_name, split_dataset in dataset.items():
                    split_path = output_path.parent / f"{output_path.stem}_{split_name}.csv"
                    split_dataset.to_csv(split_path)
            else:
                dataset.to_csv(output_path)

        elif format == "parquet":
            if isinstance(dataset, DatasetDict):
                for split_name, split_dataset in dataset.items():
                    split_path = output_path.parent / f"{output_path.stem}_{split_name}.parquet"
                    split_dataset.to_parquet(split_path)
            else:
                dataset.to_parquet(output_path)

        logger.info(f"Dataset saved to {output_path}")
