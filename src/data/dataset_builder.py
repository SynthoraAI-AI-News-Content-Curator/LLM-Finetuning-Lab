"""Dataset builder for SynthoraAI integration."""

import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

from datasets import Dataset
import requests

logger = logging.getLogger(__name__)


class DatasetBuilder:
    """
    Build training datasets from SynthoraAI API.

    Example:
        >>> builder = DatasetBuilder(
        ...     api_url="https://ai-content-curator-backend.vercel.app"
        ... )
        >>> dataset = builder.build_summarization_dataset(limit=1000)
    """

    def __init__(self, api_url: str = "https://ai-content-curator-backend.vercel.app"):
        """
        Initialize dataset builder.

        Args:
            api_url: SynthoraAI backend API URL
        """
        self.api_url = api_url.rstrip("/")
        logger.info(f"Initialized DatasetBuilder with API: {self.api_url}")

    def fetch_articles(
        self,
        limit: int = 1000,
        source: Optional[str] = None,
        skip: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Fetch articles from SynthoraAI API.

        Args:
            limit: Maximum number of articles to fetch
            source: Filter by source (optional)
            skip: Number of articles to skip

        Returns:
            List of article dictionaries
        """
        articles = []
        page = 1
        per_page = min(100, limit)

        logger.info(f"Fetching articles (limit={limit}, source={source})")

        while len(articles) < limit:
            params = {
                "page": page,
                "limit": per_page,
            }
            if source:
                params["source"] = source

            try:
                response = requests.get(
                    f"{self.api_url}/api/articles",
                    params=params,
                    timeout=30,
                )
                response.raise_for_status()

                data = response.json()
                batch = data.get("data", [])

                if not batch:
                    break

                articles.extend(batch)
                page += 1

                logger.info(f"Fetched {len(articles)} articles so far...")

                if len(batch) < per_page:
                    break

            except Exception as e:
                logger.error(f"Error fetching articles: {e}")
                break

        return articles[:limit]

    def build_summarization_dataset(
        self,
        limit: int = 1000,
        min_summary_length: int = 50,
        max_summary_length: int = 500,
    ) -> Dataset:
        """
        Build summarization dataset.

        Args:
            limit: Number of articles to fetch
            min_summary_length: Minimum summary length
            max_summary_length: Maximum summary length

        Returns:
            Dataset for summarization training
        """
        logger.info("Building summarization dataset")

        articles = self.fetch_articles(limit=limit)

        # Filter and format for summarization
        examples = []
        for article in articles:
            if not article.get("content") or not article.get("summary"):
                continue

            summary = article["summary"]
            if not (min_summary_length <= len(summary) <= max_summary_length):
                continue

            examples.append({
                "id": article.get("_id", ""),
                "content": article["content"],
                "summary": summary,
                "title": article.get("title", ""),
                "source": article.get("source", {}).get("name", ""),
                "url": article.get("url", ""),
            })

        logger.info(f"Built summarization dataset with {len(examples)} examples")

        return Dataset.from_list(examples)

    def build_classification_dataset(
        self,
        limit: int = 1000,
        topic_field: str = "topics",
    ) -> Dataset:
        """
        Build classification dataset.

        Args:
            limit: Number of articles to fetch
            topic_field: Field containing topic labels

        Returns:
            Dataset for classification training
        """
        logger.info("Building classification dataset")

        articles = self.fetch_articles(limit=limit)

        # Define topic to ID mapping
        topic_to_id = {
            "politics": 0,
            "economy": 1,
            "health": 2,
            "technology": 3,
            "education": 4,
            "environment": 5,
            "foreign_policy": 6,
            "defense": 7,
            "justice": 8,
            "infrastructure": 9,
            "energy": 10,
            "agriculture": 11,
            "immigration": 12,
            "social_services": 13,
            "other": 14,
        }

        examples = []
        for article in articles:
            if not article.get("content"):
                continue

            topics = article.get(topic_field, [])
            if not topics:
                continue

            # Use first topic as primary label
            primary_topic = topics[0] if isinstance(topics, list) else topics
            label_id = topic_to_id.get(primary_topic, topic_to_id["other"])

            examples.append({
                "id": article.get("_id", ""),
                "content": article["content"],
                "label": label_id,
                "label_text": primary_topic,
                "all_topics": topics,
            })

        logger.info(f"Built classification dataset with {len(examples)} examples")

        return Dataset.from_list(examples)

    def build_qa_dataset(
        self,
        limit: int = 500,
    ) -> Dataset:
        """
        Build Q&A dataset from articles.

        Args:
            limit: Number of articles to fetch

        Returns:
            Dataset for Q&A training
        """
        logger.info("Building Q&A dataset")

        articles = self.fetch_articles(limit=limit)

        examples = []
        for article in articles:
            if not article.get("content"):
                continue

            # Generate simple Q&A pairs
            examples.append({
                "id": article.get("_id", ""),
                "context": article["content"],
                "question": f"What is this article about?",
                "answer": article.get("summary", article.get("title", "")),
            })

        logger.info(f"Built Q&A dataset with {len(examples)} examples")

        return Dataset.from_list(examples)
