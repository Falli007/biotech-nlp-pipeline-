"""
BiomedBERT binary classifier for the Biotech NLP Pipeline.

Handles PubMedQA yes/no binary classification using
``microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext``.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# PyTorch dataset
# ------------------------------------------------------------------

class _BinaryDataset(TorchDataset):
    """Simple PyTorch dataset wrapping tokenised inputs and labels."""

    def __init__(
        self,
        encodings: Dict[str, torch.Tensor],
        labels: List[int],
    ) -> None:
        """Initialise with tokeniser output and integer labels.

        Args:
            encodings: Dict produced by a HuggingFace tokeniser.
            labels: Integer labels (0 or 1).
        """
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return a single sample as a dict of tensors."""
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ------------------------------------------------------------------
# Classifier
# ------------------------------------------------------------------

class BiotechBinaryClassifier:
    """Binary classifier built on BiomedBERT for PubMedQA yes/no.

    Typical usage::

        clf = BiotechBinaryClassifier()
        clf.train(train_df)
        metrics = clf.evaluate(val_df)
        preds = clf.predict(["Does aspirin reduce inflammation?"])
    """

    MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

    def __init__(
        self,
        model_name: Optional[str] = None,
        num_labels: int = 2,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the classifier, tokeniser, and model.

        Args:
            model_name: HuggingFace model identifier. Defaults to
                        BiomedBERT.
            num_labels: Number of output classes (2 for binary).
            device: ``"cuda"`` or ``"cpu"``.  Auto-detected if ``None``.
        """
        self.config = ConfigLoader()
        self.model_name = model_name or self.config.get_model_name("classifier")
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history: List[Dict[str, float]] = []
        self.label_map: Dict[int, str] = {0: "no", 1: "yes"}

        logger.info("Loading tokenizer: %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        logger.info("Loading model: %s (num_labels=%d)", self.model_name, num_labels)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=num_labels
        )
        self.model.to(self.device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _tokenize(
        self, texts: List[str], max_length: int = 512
    ) -> Dict[str, torch.Tensor]:
        """Tokenise a list of text strings.

        Args:
            texts: Input strings.
            max_length: Maximum token length.

        Returns:
            Dict of padded/truncated tensors.
        """
        return self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

    def _build_dataloader(
        self,
        df: pd.DataFrame,
        batch_size: int = 16,
        max_length: int = 512,
        shuffle: bool = True,
    ) -> DataLoader:
        """Build a PyTorch DataLoader from a labelled DataFrame.

        Args:
            df: Must have columns ``text`` and ``label``.
            batch_size: Batch size.
            max_length: Max token length.
            shuffle: Whether to shuffle.

        Returns:
            A ``DataLoader`` instance.
        """
        texts = df["text"].tolist()
        labels = df["label"].tolist()
        encodings = self._tokenize(texts, max_length=max_length)
        dataset = _BinaryDataset(encodings, labels)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        learning_rate: Optional[float] = None,
        max_length: Optional[int] = None,
        warmup_steps: Optional[int] = None,
        weight_decay: Optional[float] = None,
    ) -> List[Dict[str, float]]:
        """Train the binary classifier with a PyTorch loop.

        Args:
            train_df: Training data with ``text`` and ``label`` columns.
            val_df: Optional validation DataFrame.
            epochs: Number of epochs.
            batch_size: Training batch size.
            learning_rate: Peak learning rate.
            max_length: Maximum token length.
            warmup_steps: Linear warm-up steps.
            weight_decay: AdamW weight decay.

        Returns:
            Training history -- a list of per-epoch metric dicts.
        """
        params = self.config.get_training_params("classifier")
        epochs = epochs or params["epochs"]
        batch_size = batch_size or params["batch_size"]
        learning_rate = learning_rate or params["learning_rate"]
        max_length = max_length or params["max_length"]
        warmup_steps = warmup_steps or params["warmup_steps"]
        weight_decay = weight_decay or params["weight_decay"]

        train_loader = self._build_dataloader(
            train_df, batch_size=batch_size, max_length=max_length
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        self.model.train()
        self.training_history = []

        for epoch in range(epochs):
            total_loss = 0.0
            all_preds: List[int] = []
            all_labels: List[int] = []

            for batch in train_loader:
                optimizer.zero_grad()
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().tolist())

            avg_loss = total_loss / len(train_loader)
            train_acc = accuracy_score(all_labels, all_preds)
            epoch_metrics: Dict[str, float] = {
                "epoch": float(epoch + 1),
                "train_loss": avg_loss,
                "train_accuracy": train_acc,
            }

            # Validation
            if val_df is not None and len(val_df) > 0:
                val_metrics = self.evaluate(val_df, batch_size=batch_size, max_length=max_length)
                epoch_metrics["val_accuracy"] = val_metrics["accuracy"]
                epoch_metrics["val_f1"] = val_metrics["f1"]
                epoch_metrics["val_loss"] = val_metrics.get("loss", 0.0)

            self.training_history.append(epoch_metrics)
            logger.info(
                "Epoch %d/%d -- loss=%.4f  acc=%.4f",
                epoch + 1, epochs, avg_loss, train_acc,
            )

        return self.training_history

    def predict(
        self,
        texts: List[str],
        max_length: int = 512,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Predict labels for a list of texts.

        Args:
            texts: Input strings.
            max_length: Maximum token length.
            batch_size: Batch size for inference.

        Returns:
            A list of dicts each containing ``label``, ``label_name``,
            and ``confidence``.
        """
        self.model.eval()
        all_results: List[Dict[str, Any]] = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            encodings = self._tokenize(batch_texts, max_length=max_length)
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
                preds = np.argmax(probs, axis=-1)

            for pred, prob_row in zip(preds, probs):
                all_results.append(
                    {
                        "label": int(pred),
                        "label_name": self.label_map.get(int(pred), str(pred)),
                        "confidence": float(prob_row[pred]),
                        "probabilities": {
                            self.label_map.get(j, str(j)): float(p)
                            for j, p in enumerate(prob_row)
                        },
                    }
                )

        return all_results

    def evaluate(
        self,
        eval_df: pd.DataFrame,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> Dict[str, float]:
        """Evaluate the model on a labelled DataFrame.

        Args:
            eval_df: DataFrame with ``text`` and ``label`` columns.
            batch_size: Batch size for inference.
            max_length: Maximum token length.

        Returns:
            A dict with ``accuracy``, ``precision``, ``recall``, ``f1``,
            and ``loss``.
        """
        self.model.eval()
        eval_loader = self._build_dataloader(
            eval_df, batch_size=batch_size, max_length=max_length, shuffle=False
        )

        all_preds: List[int] = []
        all_labels: List[int] = []
        total_loss = 0.0

        with torch.no_grad():
            for batch in eval_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_loss += outputs.loss.item()
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / max(len(eval_loader), 1)
        metrics: Dict[str, float] = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision": precision_score(
                all_labels, all_preds, average="binary", zero_division=0
            ),
            "recall": recall_score(
                all_labels, all_preds, average="binary", zero_division=0
            ),
            "f1": f1_score(
                all_labels, all_preds, average="binary", zero_division=0
            ),
            "loss": avg_loss,
        }
        logger.info(
            "Evaluation -- acc=%.4f  prec=%.4f  rec=%.4f  f1=%.4f",
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )
        return metrics

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, save_dir: str) -> None:
        """Save model weights and tokeniser to *save_dir*.

        Args:
            save_dir: Directory path (created if missing).
        """
        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        logger.info("Model saved to %s", save_dir)

    def load_model(self, load_dir: str) -> None:
        """Load model weights and tokeniser from *load_dir*.

        Args:
            load_dir: Directory containing a saved model.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(load_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(load_dir)
        self.model.to(self.device)
        logger.info("Model loaded from %s", load_dir)
