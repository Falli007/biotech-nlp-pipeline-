"""
Evaluation module for the Biotech NLP Pipeline.

Provides evaluators for classification, RAG faithfulness, answer relevancy,
context precision/recall, and comprehensive RAG evaluation with BERTScore
and ROUGE metrics.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Classification evaluator
# ------------------------------------------------------------------

class ClassificationEvaluator:
    """Compute classification metrics from predictions and ground truth.

    Supports binary and multiclass settings with macro/weighted
    averaging.
    """

    def __init__(self) -> None:
        """Initialise the evaluator."""
        pass

    @staticmethod
    def evaluate(
        y_true: List[int],
        y_pred: List[int],
        label_names: Optional[List[str]] = None,
        average: str = "macro",
    ) -> Dict[str, Any]:
        """Compute accuracy, precision, recall, F1, and confusion matrix.

        Args:
            y_true: Ground-truth integer labels.
            y_pred: Predicted integer labels.
            label_names: Optional human-readable class names.
            average: Averaging strategy for multi-class metrics.

        Returns:
            Dict with ``accuracy``, ``precision``, ``recall``, ``f1``,
            ``classification_report``, and ``confusion_matrix``.
        """
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )

        metrics: Dict[str, Any] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred, average=average, zero_division=0
            ),
            "recall": recall_score(
                y_true, y_pred, average=average, zero_division=0
            ),
            "f1": f1_score(
                y_true, y_pred, average=average, zero_division=0
            ),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        }

        # Full classification report
        target_names = label_names or [str(i) for i in sorted(set(y_true))]
        metrics["classification_report"] = classification_report(
            y_true, y_pred, target_names=target_names, zero_division=0
        )

        logger.info(
            "Classification -- acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f",
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )
        return metrics


# ------------------------------------------------------------------
# Faithfulness evaluator (NLI-based)
# ------------------------------------------------------------------

class FaithfulnessEvaluator:
    """Evaluate whether a generated answer is faithful to the context.

    Uses a cross-encoder NLI model (DeBERTa-v3) to check if the
    context *entails* the generated answer.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the faithfulness evaluator.

        Args:
            model_name: NLI cross-encoder model name.
            device: ``"cuda"`` or ``"cpu"``.
        """
        import torch

        config = ConfigLoader()
        self.model_name = model_name or config.get_model_name("faithfulness")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Any = None
        self.tokenizer: Any = None

    def _load_model(self) -> None:
        """Lazily load the NLI cross-encoder model."""
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger.info("Loading faithfulness model: %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )
        self.model.to(self.device)
        self.model.eval()

    def evaluate(
        self,
        contexts: List[str],
        answers: List[str],
    ) -> Dict[str, Any]:
        """Score faithfulness of answers with respect to their contexts.

        For each (context, answer) pair the NLI model predicts
        entailment, contradiction, or neutral.  The faithfulness score
        is the average entailment probability.

        Args:
            contexts: List of context/evidence strings.
            answers: List of generated answers.

        Returns:
            Dict with ``mean_faithfulness``, ``scores``, and
            ``labels`` (per-pair).
        """
        import torch

        self._load_model()

        scores: List[float] = []
        labels: List[str] = []
        nli_label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}

        for context, answer in zip(contexts, answers):
            inputs = self.tokenizer(
                context,
                answer,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            )
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]

            # Entailment probability as faithfulness score
            entailment_score = float(probs[0])
            pred_label = nli_label_map.get(int(np.argmax(probs)), "unknown")
            scores.append(entailment_score)
            labels.append(pred_label)

        result: Dict[str, Any] = {
            "mean_faithfulness": float(np.mean(scores)) if scores else 0.0,
            "scores": scores,
            "labels": labels,
        }
        logger.info(
            "Faithfulness -- mean=%.4f (n=%d)", result["mean_faithfulness"], len(scores)
        )
        return result


# ------------------------------------------------------------------
# Answer relevancy evaluator
# ------------------------------------------------------------------

class AnswerRelevancyEvaluator:
    """Evaluate how relevant a generated answer is to the question.

    Computes cosine similarity between the question embedding and the
    answer embedding using a SentenceTransformer model.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the relevancy evaluator.

        Args:
            model_name: SentenceTransformer model name.
            device: ``"cuda"`` or ``"cpu"``.
        """
        import torch

        config = ConfigLoader()
        self.model_name = model_name or config.get_model_name("embeddings")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder: Any = None

    def _load_encoder(self) -> None:
        """Lazily load the SentenceTransformer encoder."""
        if self.encoder is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading relevancy encoder: %s", self.model_name)
        self.encoder = SentenceTransformer(self.model_name, device=self.device)

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
    ) -> Dict[str, Any]:
        """Score relevancy of answers to their questions.

        Args:
            questions: List of question strings.
            answers: List of generated answer strings.

        Returns:
            Dict with ``mean_relevancy`` and per-pair ``scores``.
        """
        from sklearn.metrics.pairwise import cosine_similarity

        self._load_encoder()

        # Encode questions and answers
        q_embs = self.encoder.encode(
            questions, convert_to_numpy=True, normalize_embeddings=True
        )
        a_embs = self.encoder.encode(
            answers, convert_to_numpy=True, normalize_embeddings=True
        )

        # Per-pair cosine similarity
        scores: List[float] = []
        for q_emb, a_emb in zip(q_embs, a_embs):
            sim = cosine_similarity(
                q_emb.reshape(1, -1), a_emb.reshape(1, -1)
            )[0][0]
            scores.append(float(sim))

        result: Dict[str, Any] = {
            "mean_relevancy": float(np.mean(scores)) if scores else 0.0,
            "scores": scores,
        }
        logger.info(
            "Answer relevancy -- mean=%.4f (n=%d)",
            result["mean_relevancy"],
            len(scores),
        )
        return result


# ------------------------------------------------------------------
# Context precision evaluator
# ------------------------------------------------------------------

class ContextPrecisionEvaluator:
    """Evaluate whether retrieved chunks are relevant to the question.

    For each query, measures the fraction of retrieved chunks that are
    semantically similar to the question (above a threshold).
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        threshold: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the context precision evaluator.

        Args:
            model_name: SentenceTransformer model name.
            threshold: Cosine similarity threshold for relevance.
            device: ``"cuda"`` or ``"cpu"``.
        """
        import torch

        config = ConfigLoader()
        self.model_name = model_name or config.get_model_name("embeddings")
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder: Any = None

    def _load_encoder(self) -> None:
        """Lazily load the SentenceTransformer encoder."""
        if self.encoder is not None:
            return
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(self.model_name, device=self.device)

    def evaluate(
        self,
        questions: List[str],
        retrieved_chunks_list: List[List[str]],
    ) -> Dict[str, Any]:
        """Compute context precision for a set of queries.

        Args:
            questions: List of query strings.
            retrieved_chunks_list: For each query, a list of retrieved
                                  chunk texts.

        Returns:
            Dict with ``mean_precision`` and per-query ``scores``.
        """
        from sklearn.metrics.pairwise import cosine_similarity

        self._load_encoder()

        scores: List[float] = []

        for question, chunks in zip(questions, retrieved_chunks_list):
            if not chunks:
                scores.append(0.0)
                continue

            # Encode question and its retrieved chunks
            q_emb = self.encoder.encode(
                [question], convert_to_numpy=True, normalize_embeddings=True
            )
            c_embs = self.encoder.encode(
                chunks, convert_to_numpy=True, normalize_embeddings=True
            )

            # Compute similarities
            sims = cosine_similarity(q_emb, c_embs)[0]
            # Fraction of chunks above threshold
            relevant_count = int(np.sum(sims >= self.threshold))
            precision = relevant_count / len(chunks)
            scores.append(precision)

        result: Dict[str, Any] = {
            "mean_precision": float(np.mean(scores)) if scores else 0.0,
            "scores": scores,
        }
        logger.info(
            "Context precision -- mean=%.4f (n=%d)",
            result["mean_precision"],
            len(scores),
        )
        return result


# ------------------------------------------------------------------
# Context recall evaluator
# ------------------------------------------------------------------

class ContextRecallEvaluator:
    """Evaluate how well the retrieved context covers the ground truth.

    Measures the fraction of ground-truth answer sentences that are
    semantically represented in the retrieved chunks.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        threshold: float = 0.3,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the context recall evaluator.

        Args:
            model_name: SentenceTransformer model name.
            threshold: Similarity threshold for coverage.
            device: ``"cuda"`` or ``"cpu"``.
        """
        import torch

        config = ConfigLoader()
        self.model_name = model_name or config.get_model_name("embeddings")
        self.threshold = threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder: Any = None

    def _load_encoder(self) -> None:
        """Lazily load the SentenceTransformer encoder."""
        if self.encoder is not None:
            return
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(self.model_name, device=self.device)

    def evaluate(
        self,
        ground_truths: List[str],
        retrieved_chunks_list: List[List[str]],
    ) -> Dict[str, Any]:
        """Compute context recall against ground-truth answers.

        Args:
            ground_truths: List of ground-truth answer strings.
            retrieved_chunks_list: For each answer, a list of retrieved
                                  chunk texts.

        Returns:
            Dict with ``mean_recall`` and per-query ``scores``.
        """
        from sklearn.metrics.pairwise import cosine_similarity

        self._load_encoder()

        scores: List[float] = []

        for gt, chunks in zip(ground_truths, retrieved_chunks_list):
            if not chunks or not gt.strip():
                scores.append(0.0)
                continue

            # Split ground truth into sentences for fine-grained recall
            gt_sentences = [s.strip() for s in gt.split(".") if s.strip()]
            if not gt_sentences:
                scores.append(0.0)
                continue

            # Encode ground-truth sentences and chunks
            gt_embs = self.encoder.encode(
                gt_sentences, convert_to_numpy=True, normalize_embeddings=True
            )
            c_embs = self.encoder.encode(
                chunks, convert_to_numpy=True, normalize_embeddings=True
            )

            # For each GT sentence check if any chunk covers it
            covered = 0
            for gt_emb in gt_embs:
                sims = cosine_similarity(
                    gt_emb.reshape(1, -1), c_embs
                )[0]
                if np.max(sims) >= self.threshold:
                    covered += 1

            recall = covered / len(gt_sentences)
            scores.append(recall)

        result: Dict[str, Any] = {
            "mean_recall": float(np.mean(scores)) if scores else 0.0,
            "scores": scores,
        }
        logger.info(
            "Context recall -- mean=%.4f (n=%d)",
            result["mean_recall"],
            len(scores),
        )
        return result


# ------------------------------------------------------------------
# RAG evaluator (BERTScore + ROUGE)
# ------------------------------------------------------------------

class RAGEvaluator:
    """Comprehensive RAG evaluation with BERTScore and ROUGE.

    Combines automatic text-generation metrics to assess the quality
    of RAG-generated answers against reference answers.
    """

    def __init__(self) -> None:
        """Initialise the RAG evaluator."""
        pass

    @staticmethod
    def compute_bertscore(
        predictions: List[str],
        references: List[str],
        lang: str = "en",
    ) -> Dict[str, Any]:
        """Compute BERTScore for predicted vs reference texts.

        Args:
            predictions: Generated answer strings.
            references: Reference/gold answer strings.
            lang: Language code.

        Returns:
            Dict with ``precision``, ``recall``, ``f1`` (mean values)
            and per-sample ``scores``.
        """
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            predictions, references, lang=lang, verbose=False
        )

        result: Dict[str, Any] = {
            "precision": float(P.mean()),
            "recall": float(R.mean()),
            "f1": float(F1.mean()),
            "scores": {
                "precision": P.tolist(),
                "recall": R.tolist(),
                "f1": F1.tolist(),
            },
        }
        logger.info(
            "BERTScore -- P=%.4f  R=%.4f  F1=%.4f",
            result["precision"],
            result["recall"],
            result["f1"],
        )
        return result

    @staticmethod
    def compute_rouge(
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, Any]:
        """Compute ROUGE scores for predicted vs reference texts.

        Args:
            predictions: Generated answer strings.
            references: Reference/gold answer strings.

        Returns:
            Dict with ``rouge1``, ``rouge2``, ``rougeL`` (each with
            ``precision``, ``recall``, ``fmeasure``).
        """
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )

        # Accumulate per-sample scores
        all_scores: Dict[str, List[Dict[str, float]]] = {
            "rouge1": [],
            "rouge2": [],
            "rougeL": [],
        }

        for pred, ref in zip(predictions, references):
            score = scorer.score(ref, pred)
            for key in all_scores:
                all_scores[key].append(
                    {
                        "precision": score[key].precision,
                        "recall": score[key].recall,
                        "fmeasure": score[key].fmeasure,
                    }
                )

        # Compute means
        result: Dict[str, Any] = {}
        for key in all_scores:
            precisions = [s["precision"] for s in all_scores[key]]
            recalls = [s["recall"] for s in all_scores[key]]
            fmeasures = [s["fmeasure"] for s in all_scores[key]]
            result[key] = {
                "precision": float(np.mean(precisions)),
                "recall": float(np.mean(recalls)),
                "fmeasure": float(np.mean(fmeasures)),
            }

        logger.info(
            "ROUGE -- R1=%.4f  R2=%.4f  RL=%.4f",
            result["rouge1"]["fmeasure"],
            result["rouge2"]["fmeasure"],
            result["rougeL"]["fmeasure"],
        )
        return result

    def evaluate(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, Any]:
        """Run full RAG evaluation (BERTScore + ROUGE).

        Args:
            predictions: Generated answer strings.
            references: Reference/gold answer strings.

        Returns:
            Combined dict with ``bertscore`` and ``rouge`` sub-dicts.
        """
        bertscore_results = self.compute_bertscore(predictions, references)
        rouge_results = self.compute_rouge(predictions, references)

        return {
            "bertscore": bertscore_results,
            "rouge": rouge_results,
        }


# ------------------------------------------------------------------
# Utility: save results
# ------------------------------------------------------------------

def save_evaluation_results(
    results: Dict[str, Any],
    save_path: str,
) -> None:
    """Save evaluation results to a JSON file.

    Args:
        results: Dict of evaluation results.
        save_path: File path for the JSON output.
    """
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # Convert numpy types to Python natives for JSON serialisation
    def _convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_convert(v) for v in obj]
        return obj

    serialisable = _convert(results)

    with open(save_path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2, ensure_ascii=True)

    logger.info("Evaluation results saved to %s", save_path)
