"""Data processing and preprocessing utilities."""

import re
import logging
from typing import List, Dict, Any, Optional

from datasets import Dataset
import nltk

logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class DataProcessor:
    """
    Data preprocessing and cleaning utilities.

    Example:
        >>> processor = DataProcessor()
        >>> dataset = processor.process(raw_dataset)
    """

    def __init__(
        self,
        clean_text: bool = True,
        remove_duplicates: bool = True,
        min_length: int = 50,
        max_length: int = 5000,
    ):
        """
        Initialize data processor.

        Args:
            clean_text: Whether to clean text content
            remove_duplicates: Whether to remove duplicate articles
            min_length: Minimum article length (characters)
            max_length: Maximum article length (characters)
        """
        self.clean_text = clean_text
        self.remove_duplicates = remove_duplicates
        self.min_length = min_length
        self.max_length = max_length

    def clean_article_text(self, text: str) -> str:
        """
        Clean article text.

        Args:
            text: Raw text

        Returns:
            Cleaned text
        """
        if not text:
            return ""

        # Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Remove special characters (keep basic punctuation)
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def filter_by_length(self, examples: Dict[str, List]) -> Dict[str, bool]:
        """Filter examples by content length."""
        content_lengths = [len(c) for c in examples.get("content", [])]

        return {
            "keep": [
                self.min_length <= length <= self.max_length
                for length in content_lengths
            ]
        }

    def process(
        self,
        dataset: Dataset,
        content_column: str = "content",
        summary_column: Optional[str] = "summary",
    ) -> Dataset:
        """
        Process and clean dataset.

        Args:
            dataset: Input dataset
            content_column: Name of content column
            summary_column: Name of summary column (optional)

        Returns:
            Processed dataset
        """
        logger.info(f"Processing dataset with {len(dataset)} examples")

        # Clean text
        if self.clean_text:
            logger.info("Cleaning text content")

            def clean_examples(examples):
                examples[content_column] = [
                    self.clean_article_text(text)
                    for text in examples[content_column]
                ]
                if summary_column and summary_column in examples:
                    examples[summary_column] = [
                        self.clean_article_text(text)
                        for text in examples[summary_column]
                    ]
                return examples

            dataset = dataset.map(clean_examples, batched=True)

        # Filter by length
        logger.info("Filtering by length")
        dataset = dataset.filter(
            lambda x: self.min_length <= len(x[content_column]) <= self.max_length
        )

        # Remove duplicates
        if self.remove_duplicates:
            logger.info("Removing duplicates")
            original_len = len(dataset)

            # Create a set to track seen content
            seen = set()
            indices_to_keep = []

            for idx, example in enumerate(dataset):
                content_hash = hash(example[content_column])
                if content_hash not in seen:
                    seen.add(content_hash)
                    indices_to_keep.append(idx)

            dataset = dataset.select(indices_to_keep)
            logger.info(f"Removed {original_len - len(dataset)} duplicates")

        logger.info(f"Processed dataset contains {len(dataset)} examples")

        return dataset

    def extract_sentences(self, text: str, max_sentences: int = 5) -> List[str]:
        """Extract first N sentences from text."""
        sentences = nltk.sent_tokenize(text)
        return sentences[:max_sentences]

    def create_extractive_summary(
        self,
        text: str,
        num_sentences: int = 3,
    ) -> str:
        """
        Create extractive summary by selecting top sentences.

        Args:
            text: Input text
            num_sentences: Number of sentences to extract

        Returns:
            Extractive summary
        """
        sentences = self.extract_sentences(text, max_sentences=num_sentences * 2)

        # Simple scoring: prefer sentences with more content words
        def score_sentence(sent):
            words = sent.split()
            # Prefer longer sentences (up to a point)
            length_score = min(len(words), 20) / 20.0
            return length_score

        # Score and sort sentences
        scored = [(score_sentence(s), s) for s in sentences]
        scored.sort(reverse=True)

        # Return top N sentences in original order
        top_sentences = [s for _, s in scored[:num_sentences]]
        summary_sentences = []

        for sent in sentences:
            if sent in top_sentences:
                summary_sentences.append(sent)

        return " ".join(summary_sentences)
