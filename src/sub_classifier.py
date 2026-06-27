"""
BiomedBERT sub-classifier for the Biotech NLP Pipeline.

Classifies MedMCQA samples into fine-grained ``topic_name`` categories
(up to 20 biotech topics) using
``microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext``.

Follows the same architectural pattern as ``multiclass_classifier.py``
but targets the topic-level label field instead of subject-level.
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# PyTorch dataset
# ------------------------------------------------------------------

class _SubClassDataset(TorchDataset):
    """PyTorch dataset for topic-level sub-classification."""

    def __init__(
        self,
        encodings: Dict[str, torch.Tensor],
        labels: List[int],
    ) -> None:
        """Initialise with tokeniser output and integer labels.

        Args:
            encodings: Dict produced by a HuggingFace tokeniser.
            labels: Integer class labels.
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
# Sub-classifier
# ------------------------------------------------------------------

class BiotechSubClassifier:
    """Fine-grained sub-classifier for MedMCQA topic categories.

    Designed for the ``topic_name`` field which provides finer-grained
    labels than the broader ``subject_name`` used by
    ``BiotechMulticlassClassifier``.

    Typical usage::

        sub = BiotechSubClassifier(num_labels=20)
        sub.train(train_df)
        metrics = sub.evaluate(val_df)
        preds = sub.predict(["What enzyme catalyses DNA replication?"])
    """

    MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"

    def __init__(
        self,
        model_name: Optional[str] = None,
        num_labels: int = 20,
        label_names: Optional[List[str]] = None,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the sub-classifier.

        Args:
            model_name: HuggingFace model identifier.
            num_labels: Number of output topic classes.
            label_names: Human-readable topic names.
            device: ``"cuda"`` or ``"cpu"``.
        """
        self.config = ConfigLoader()
        self.model_name = model_name or self.config.get_model_name("sub_classifier")
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history: List[Dict[str, float]] = []

        # Label mapping
        self.label_names: List[str] = label_names or []
        self.label_to_id: Dict[str, int] = {}
        self.id_to_label: Dict[int, str] = {}
        if label_names:
            self._set_label_names(label_names)

        logger.info("Loading sub-classifier tokenizer: %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        logger.info(
            "Loading sub-classifier model: %s (num_labels=%d)",
            self.model_name,
            self.num_labels,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=self.num_labels
        )
        self.model.to(self.device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_label_names(self, names: List[str]) -> None:
        """Set up label-name <-> id mappings.

        Args:
            names: Ordered list of topic names.
        """
        self.label_names = names
        self.label_to_id = {n: i for i, n in enumerate(names)}
        self.id_to_label = {i: n for i, n in enumerate(names)}

    def _tokenize(
        self, texts: List[str], max_length: int = 512
    ) -> Dict[str, torch.Tensor]:
        """Tokenise a list of strings.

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
        """Build a DataLoader from a labelled DataFrame.

        Args:
            df: Must have ``text`` and ``label`` columns.
            batch_size: Batch size.
            max_length: Max token length.
            shuffle: Whether to shuffle.

        Returns:
            A DataLoader.
        """
        texts = df["text"].tolist()
        labels = df["label"].tolist()
        encodings = self._tokenize(texts, max_length=max_length)
        dataset = _SubClassDataset(encodings, labels)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def _infer_labels_from_df(self, df: pd.DataFrame) -> None:
        """Auto-detect label names from a DataFrame if not already set.

        Args:
            df: DataFrame that should contain ``label_name`` or
                ``topic_name`` column.
        """
        if self.label_names:
            return
        name_col = None
        for col in ("label_name", "topic_name"):
            if col in df.columns:
                name_col = col
                break
        if name_col is not None:
            names = sorted(df[name_col].unique())
            self._set_label_names(names)
            self.num_labels = len(names)
            # Reinitialise model head for the detected label count
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, num_labels=self.num_labels
            )
            self.model.to(self.device)
            logger.info(
                "Auto-detected %d topic labels from column '%s'",
                self.num_labels,
                name_col,
            )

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
        """Train the sub-classifier.

        Args:
            train_df: Training data (``text``, ``label``).
            val_df: Optional validation data.
            epochs: Number of training epochs.
            batch_size: Batch size.
            learning_rate: Peak learning rate.
            max_length: Max token length.
            warmup_steps: Warm-up steps.
            weight_decay: Weight decay.

        Returns:
            Training history as a list of per-epoch metric dicts.
        """
        self._infer_labels_from_df(train_df)

        params = self.config.get_training_params("sub_classifier")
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
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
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

                # Gradient clipping for training stability
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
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

            # Validation pass
            if val_df is not None and len(val_df) > 0:
                val_metrics = self.evaluate(
                    val_df, batch_size=batch_size, max_length=max_length
                )
                epoch_metrics["val_accuracy"] = val_metrics["accuracy"]
                epoch_metrics["val_f1_macro"] = val_metrics["f1_macro"]
                epoch_metrics["val_loss"] = val_metrics.get("loss", 0.0)

            self.training_history.append(epoch_metrics)
            logger.info(
                "Epoch %d/%d -- loss=%.4f  acc=%.4f",
                epoch + 1,
                epochs,
                avg_loss,
                train_acc,
            )

        return self.training_history

    def predict(
        self,
        texts: List[str],
        max_length: int = 512,
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """Predict topic labels for input texts.

        Args:
            texts: Input strings.
            max_length: Maximum token length.
            batch_size: Batch size for inference.

        Returns:
            List of dicts with ``label``, ``label_name``, ``confidence``,
            and ``probabilities``.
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
                label_name = self.id_to_label.get(int(pred), str(pred))
                prob_dict = {
                    self.id_to_label.get(j, str(j)): float(p)
                    for j, p in enumerate(prob_row)
                }
                all_results.append(
                    {
                        "label": int(pred),
                        "label_name": label_name,
                        "confidence": float(prob_row[pred]),
                        "probabilities": prob_dict,
                    }
                )

        return all_results

    def evaluate(
        self,
        eval_df: pd.DataFrame,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> Dict[str, Any]:
        """Evaluate the sub-classifier on a labelled DataFrame.

        Args:
            eval_df: DataFrame with ``text`` and ``label`` columns.
            batch_size: Inference batch size.
            max_length: Max token length.

        Returns:
            Dict with accuracy, precision, recall, F1 (macro + weighted),
            and loss.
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
        metrics: Dict[str, Any] = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision_macro": precision_score(
                all_labels, all_preds, average="macro", zero_division=0
            ),
            "recall_macro": recall_score(
                all_labels, all_preds, average="macro", zero_division=0
            ),
            "f1_macro": f1_score(
                all_labels, all_preds, average="macro", zero_division=0
            ),
            "precision_weighted": precision_score(
                all_labels, all_preds, average="weighted", zero_division=0
            ),
            "recall_weighted": recall_score(
                all_labels, all_preds, average="weighted", zero_division=0
            ),
            "f1_weighted": f1_score(
                all_labels, all_preds, average="weighted", zero_division=0
            ),
            "loss": avg_loss,
        }
        logger.info(
            "Sub-classifier Eval -- acc=%.4f  f1_macro=%.4f  f1_weighted=%.4f",
            metrics["accuracy"],
            metrics["f1_macro"],
            metrics["f1_weighted"],
        )
        return metrics

    def generate_classification_report(
        self,
        eval_df: pd.DataFrame,
        max_length: int = 512,
        batch_size: int = 32,
    ) -> str:
        """Generate a sklearn-style classification report.

        Args:
            eval_df: Labelled evaluation DataFrame.
            max_length: Max token length.
            batch_size: Inference batch size.

        Returns:
            A formatted classification report string.
        """
        self.model.eval()
        texts = eval_df["text"].tolist()
        true_labels = eval_df["label"].tolist()

        predicted: List[int] = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            encodings = self._tokenize(batch_texts, max_length=max_length)
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                predicted.extend(preds)

        target_names = (
            self.label_names
            if self.label_names
            else [str(i) for i in range(self.num_labels)]
        )
        return classification_report(
            true_labels, predicted, target_names=target_names, zero_division=0
        )

    def generate_confusion_matrix(
        self,
        eval_df: pd.DataFrame,
        max_length: int = 512,
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, List[str]]:
        """Compute the confusion matrix for the evaluation set.

        Args:
            eval_df: Labelled evaluation DataFrame.
            max_length: Max token length.
            batch_size: Inference batch size.

        Returns:
            A tuple of (confusion_matrix_array, label_names).
        """
        self.model.eval()
        texts = eval_df["text"].tolist()
        true_labels = eval_df["label"].tolist()

        predicted: List[int] = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            encodings = self._tokenize(batch_texts, max_length=max_length)
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
                predicted.extend(preds)

        cm = confusion_matrix(true_labels, predicted)
        names = (
            self.label_names
            if self.label_names
            else [str(i) for i in range(self.num_labels)]
        )
        return cm, names

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_model(self, save_dir: str) -> None:
        """Save model, tokeniser, and label metadata.

        Args:
            save_dir: Target directory.
        """
        import json

        os.makedirs(save_dir, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)

        # Persist label mapping alongside the model
        meta = {
            "label_names": self.label_names,
            "label_to_id": self.label_to_id,
            "id_to_label": {str(k): v for k, v in self.id_to_label.items()},
            "num_labels": self.num_labels,
        }
        with open(
            os.path.join(save_dir, "label_meta.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump(meta, fh, indent=2)
        logger.info("Sub-classifier model saved to %s", save_dir)

    def load_model(self, load_dir: str) -> None:
        """Load model, tokeniser, and label metadata.

        Args:
            load_dir: Directory containing a saved model.
        """
        import json

        self.tokenizer = AutoTokenizer.from_pretrained(load_dir)

        meta_path = os.path.join(load_dir, "label_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            self.label_names = meta.get("label_names", [])
            self.label_to_id = meta.get("label_to_id", {})
            self.id_to_label = {
                int(k): v for k, v in meta.get("id_to_label", {}).items()
            }
            self.num_labels = meta.get("num_labels", self.num_labels)

        self.model = AutoModelForSequenceClassification.from_pretrained(load_dir)
        self.model.to(self.device)
        logger.info("Sub-classifier model loaded from %s", load_dir)
