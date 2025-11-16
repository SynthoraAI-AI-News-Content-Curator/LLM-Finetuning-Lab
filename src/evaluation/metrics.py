"""Evaluation metrics implementation."""

import logging
from typing import List, Dict
import numpy as np

logger = logging.getLogger(__name__)


def compute_rouge(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute ROUGE scores.

    Args:
        predictions: List of predicted summaries
        references: List of reference summaries

    Returns:
        Dictionary of ROUGE scores
    """
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        logger.warning("rouge-score not installed. Install with: pip install rouge-score")
        return {}

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)

    return {
        "rouge1": np.mean(rouge1_scores),
        "rouge2": np.mean(rouge2_scores),
        "rougeL": np.mean(rougeL_scores),
    }


def compute_bleu(
    predictions: List[str],
    references: List[str],
) -> float:
    """
    Compute BLEU score.

    Args:
        predictions: List of predicted texts
        references: List of reference texts

    Returns:
        BLEU score
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    except ImportError:
        logger.warning("NLTK not installed. Install with: pip install nltk")
        return 0.0

    smoothie = SmoothingFunction().method4
    scores = []

    for pred, ref in zip(predictions, references):
        pred_tokens = pred.split()
        ref_tokens = [ref.split()]

        score = sentence_bleu(
            ref_tokens,
            pred_tokens,
            smoothing_function=smoothie,
        )
        scores.append(score)

    return np.mean(scores)


def compute_bertscore(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    """
    Compute BERTScore.

    Args:
        predictions: List of predicted texts
        references: List of reference texts
        lang: Language code

    Returns:
        Dictionary of BERTScore metrics
    """
    try:
        from bert_score import score
    except ImportError:
        logger.warning("bert-score not installed. Install with: pip install bert-score")
        return {}

    P, R, F1 = score(predictions, references, lang=lang, verbose=False)

    return {
        "bertscore_precision": P.mean().item(),
        "bertscore_recall": R.mean().item(),
        "bertscore_f1": F1.mean().item(),
    }


def compute_accuracy(
    predictions: List[int],
    references: List[int],
) -> float:
    """
    Compute classification accuracy.

    Args:
        predictions: List of predicted labels
        references: List of reference labels

    Returns:
        Accuracy score
    """
    correct = sum(p == r for p, r in zip(predictions, references))
    return correct / len(predictions) if predictions else 0.0


def compute_f1(
    predictions: List[int],
    references: List[int],
    average: str = "weighted",
) -> float:
    """
    Compute F1 score.

    Args:
        predictions: List of predicted labels
        references: List of reference labels
        average: Averaging strategy

    Returns:
        F1 score
    """
    try:
        from sklearn.metrics import f1_score
    except ImportError:
        logger.warning("scikit-learn not installed")
        return 0.0

    return f1_score(references, predictions, average=average)
