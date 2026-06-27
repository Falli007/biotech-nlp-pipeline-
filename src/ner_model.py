"""
BioBERT Named Entity Recognition model for the Biotech NLP Pipeline.

Fine-tunes ``dmis-lab/biobert-v1.1`` on the BC2GM corpus for gene-mention
NER using IOB2 tagging (O, B-Gene, I-Gene).  Also supports inference
with the production model ``d4data/biomedical-ner-all``.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset as TorchDataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Label schema
# ------------------------------------------------------------------

NER_LABELS: List[str] = ["O", "B-Gene", "I-Gene"]
LABEL_TO_ID: Dict[str, int] = {lab: i for i, lab in enumerate(NER_LABELS)}
ID_TO_LABEL: Dict[int, str] = {i: lab for i, lab in enumerate(NER_LABELS)}


# ------------------------------------------------------------------
# Tokenisation helpers
# ------------------------------------------------------------------

def tokenize_for_ner(
    tokens: List[str],
    ner_tags: List[int],
    tokenizer: Any,
    max_length: int = 256,
    label_all_tokens: bool = False,
) -> Dict[str, Any]:
    """Tokenise a pre-tokenised sentence and align NER labels to sub-words.

    HuggingFace tokenisers may split a single word into multiple sub-word
    tokens.  This function aligns the original per-word labels with the
    sub-word tokens using ``word_ids()``.

    Args:
        tokens: List of word-level tokens.
        ner_tags: Integer NER tags (0=O, 1=B-Gene, 2=I-Gene).
        tokenizer: A HuggingFace tokeniser instance.
        max_length: Maximum sequence length.
        label_all_tokens: If ``True`` every sub-word piece of a word
            receives the word's label; otherwise only the first piece
            does and the rest get ``-100`` (ignored by the loss).

    Returns:
        A dict with ``input_ids``, ``attention_mask``, and ``labels``.
    """
    # Tokenise the pre-split words with is_split_into_words=True
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors="pt",
    )

    # Build aligned label sequence
    word_ids = encoding.word_ids(batch_index=0)  # map sub-word -> word index
    aligned_labels: List[int] = []
    previous_word_id: Optional[int] = None

    for word_id in word_ids:
        if word_id is None:
            # Special tokens ([CLS], [SEP], [PAD]) get -100
            aligned_labels.append(-100)
        elif word_id != previous_word_id:
            # First sub-word of a new word -> use original label
            aligned_labels.append(ner_tags[word_id])
        else:
            # Continuation sub-word
            if label_all_tokens:
                aligned_labels.append(ner_tags[word_id])
            else:
                aligned_labels.append(-100)
        previous_word_id = word_id

    encoding["labels"] = torch.tensor([aligned_labels], dtype=torch.long)
    return encoding


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def compute_ner_metrics(
    true_labels: List[List[str]],
    pred_labels: List[List[str]],
) -> Dict[str, float]:
    """Compute NER metrics using ``seqeval``.

    Args:
        true_labels: Ground-truth label sequences (string tags).
        pred_labels: Predicted label sequences (string tags).

    Returns:
        Dict with ``precision``, ``recall``, ``f1``, and
        ``accuracy`` (token-level).
    """
    from seqeval.metrics import (
        accuracy_score as seq_accuracy,
        f1_score as seq_f1,
        precision_score as seq_precision,
        recall_score as seq_recall,
    )

    metrics: Dict[str, float] = {
        "precision": seq_precision(true_labels, pred_labels),
        "recall": seq_recall(true_labels, pred_labels),
        "f1": seq_f1(true_labels, pred_labels),
        "accuracy": seq_accuracy(true_labels, pred_labels),
    }
    return metrics


# ------------------------------------------------------------------
# PyTorch dataset
# ------------------------------------------------------------------

class _NERDataset(TorchDataset):
    """PyTorch dataset wrapping pre-tokenised NER examples."""

    def __init__(
        self,
        encodings_list: List[Dict[str, torch.Tensor]],
    ) -> None:
        """Initialise from a list of tokenised examples.

        Args:
            encodings_list: Each element is a dict produced by
                ``tokenize_for_ner``.
        """
        # Stack all examples into single tensors
        self.input_ids = torch.cat(
            [e["input_ids"] for e in encodings_list], dim=0
        )
        self.attention_mask = torch.cat(
            [e["attention_mask"] for e in encodings_list], dim=0
        )
        self.labels = torch.cat(
            [e["labels"] for e in encodings_list], dim=0
        )

    def __len__(self) -> int:
        """Return the number of samples."""
        return self.input_ids.size(0)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return a single sample as a dict of tensors."""
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


# ------------------------------------------------------------------
# NER model
# ------------------------------------------------------------------

class BiotechNERModel:
    """BioBERT-based NER model for gene-mention recognition.

    Typical usage::

        ner = BiotechNERModel()
        ner.train(train_df, val_df)
        metrics = ner.evaluate(val_df)
        entities = ner.predict(["BRCA1 is a tumour suppressor gene."])
    """

    MODEL_NAME = "dmis-lab/biobert-v1.1"

    def __init__(
        self,
        model_name: Optional[str] = None,
        num_labels: int = 3,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the NER model, tokeniser, and label mappings.

        Args:
            model_name: HuggingFace model identifier. Defaults to
                        BioBERT v1.1.
            num_labels: Number of NER labels (3 for O/B-Gene/I-Gene).
            device: ``"cuda"`` or ``"cpu"``. Auto-detected if ``None``.
        """
        self.config = ConfigLoader()
        self.model_name = model_name or self.config.get_model_name("ner_train")
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history: List[Dict[str, float]] = []

        logger.info("Loading NER tokenizer: %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        logger.info(
            "Loading NER model: %s (num_labels=%d)",
            self.model_name,
            num_labels,
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )
        self.model.to(self.device)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_dataset(
        self,
        df: pd.DataFrame,
        max_length: int = 256,
    ) -> _NERDataset:
        """Tokenise a DataFrame of NER samples into a PyTorch dataset.

        Args:
            df: DataFrame with ``tokens`` (list[str]) and ``ner_tags``
                (list[int]) columns.
            max_length: Maximum sub-word sequence length.

        Returns:
            An ``_NERDataset`` ready for a ``DataLoader``.
        """
        all_encodings: List[Dict[str, torch.Tensor]] = []
        for _, row in df.iterrows():
            tokens = row["tokens"]
            tags = row["ner_tags"]
            enc = tokenize_for_ner(
                tokens, tags, self.tokenizer, max_length=max_length
            )
            all_encodings.append(enc)
        return _NERDataset(all_encodings)

    def _decode_predictions(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[List[List[str]], List[List[str]]]:
        """Decode model logits into string label sequences.

        Special tokens and padding (label == -100) are excluded from
        the returned sequences.

        Args:
            input_ids: Token IDs ``(batch, seq_len)``.
            logits: Raw logits ``(batch, seq_len, num_labels)``.
            labels: Optional ground-truth labels for filtering.

        Returns:
            A tuple ``(true_seqs, pred_seqs)`` where each is a list
            of label-string lists (one per example in the batch).
        """
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        true_seqs: List[List[str]] = []
        pred_seqs: List[List[str]] = []

        batch_size = preds.shape[0]
        for i in range(batch_size):
            true_seq: List[str] = []
            pred_seq: List[str] = []
            seq_len = preds.shape[1]
            for j in range(seq_len):
                if labels is not None:
                    label_val = labels[i, j].item()
                    if label_val == -100:
                        continue  # skip special / padding tokens
                    true_seq.append(ID_TO_LABEL.get(label_val, "O"))
                pred_seq.append(ID_TO_LABEL.get(int(preds[i, j]), "O"))
            true_seqs.append(true_seq)
            pred_seqs.append(pred_seq)

        return true_seqs, pred_seqs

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
        """Fine-tune the NER model on a labelled DataFrame.

        Args:
            train_df: Training data with ``tokens`` and ``ner_tags``.
            val_df: Optional validation DataFrame.
            epochs: Number of training epochs.
            batch_size: Training batch size.
            learning_rate: Peak learning rate.
            max_length: Maximum sub-word sequence length.
            warmup_steps: Linear warm-up steps.
            weight_decay: AdamW weight decay.

        Returns:
            Training history as a list of per-epoch metric dicts.
        """
        params = self.config.get_training_params("ner")
        epochs = epochs or params["epochs"]
        batch_size = batch_size or params["batch_size"]
        learning_rate = learning_rate or params["learning_rate"]
        max_length = max_length or params["max_length"]
        warmup_steps = warmup_steps or params["warmup_steps"]
        weight_decay = weight_decay or params["weight_decay"]

        # Build datasets and loaders
        train_dataset = self._prepare_dataset(train_df, max_length=max_length)
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True
        )

        # Optimiser and scheduler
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
            all_true: List[List[str]] = []
            all_pred: List[List[str]] = []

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

                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()

                # Decode batch predictions for epoch-level metrics
                true_seqs, pred_seqs = self._decode_predictions(
                    input_ids, outputs.logits, labels
                )
                all_true.extend(true_seqs)
                all_pred.extend(pred_seqs)

            avg_loss = total_loss / len(train_loader)
            train_metrics = compute_ner_metrics(all_true, all_pred)

            epoch_metrics: Dict[str, float] = {
                "epoch": float(epoch + 1),
                "train_loss": avg_loss,
                "train_f1": train_metrics["f1"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
            }

            # Optional validation
            if val_df is not None and len(val_df) > 0:
                val_results = self.evaluate(
                    val_df, batch_size=batch_size, max_length=max_length
                )
                epoch_metrics["val_f1"] = val_results["f1"]
                epoch_metrics["val_precision"] = val_results["precision"]
                epoch_metrics["val_recall"] = val_results["recall"]
                epoch_metrics["val_loss"] = val_results.get("loss", 0.0)

            self.training_history.append(epoch_metrics)
            logger.info(
                "Epoch %d/%d -- loss=%.4f  f1=%.4f",
                epoch + 1,
                epochs,
                avg_loss,
                train_metrics["f1"],
            )

        return self.training_history

    def evaluate(
        self,
        eval_df: pd.DataFrame,
        batch_size: int = 32,
        max_length: int = 256,
    ) -> Dict[str, float]:
        """Evaluate the NER model on a labelled DataFrame.

        Args:
            eval_df: DataFrame with ``tokens`` and ``ner_tags``.
            batch_size: Inference batch size.
            max_length: Maximum sub-word sequence length.

        Returns:
            Dict with ``precision``, ``recall``, ``f1``, ``accuracy``,
            and ``loss``.
        """
        self.model.eval()
        eval_dataset = self._prepare_dataset(eval_df, max_length=max_length)
        eval_loader = DataLoader(
            eval_dataset, batch_size=batch_size, shuffle=False
        )

        all_true: List[List[str]] = []
        all_pred: List[List[str]] = []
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

                true_seqs, pred_seqs = self._decode_predictions(
                    input_ids, outputs.logits, labels
                )
                all_true.extend(true_seqs)
                all_pred.extend(pred_seqs)

        avg_loss = total_loss / max(len(eval_loader), 1)
        metrics = compute_ner_metrics(all_true, all_pred)
        metrics["loss"] = avg_loss

        logger.info(
            "NER Evaluation -- prec=%.4f  rec=%.4f  f1=%.4f",
            metrics["precision"],
            metrics["recall"],
            metrics["f1"],
        )
        return metrics

    def predict(
        self,
        texts: List[str],
        max_length: int = 256,
    ) -> List[List[Dict[str, Any]]]:
        """Run NER inference on raw text strings.

        Each text is word-tokenised by whitespace, then sub-word tokenised.
        Predictions are aggregated back to word-level entities.

        Args:
            texts: List of raw text strings.
            max_length: Maximum sub-word sequence length.

        Returns:
            A list (one per input text) of entity dicts, each with
            ``word``, ``entity``, and ``score`` keys.
        """
        self.model.eval()
        all_results: List[List[Dict[str, Any]]] = []

        for text in texts:
            # Simple whitespace tokenisation for word-level tokens
            words = text.split()
            if not words:
                all_results.append([])
                continue

            # Sub-word tokenise
            encoding = self.tokenizer(
                words,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_tensors="pt",
            )
            input_ids = encoding["input_ids"].to(self.device)
            attention_mask = encoding["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                probs = torch.softmax(outputs.logits, dim=-1)
                preds = torch.argmax(probs, dim=-1).cpu().numpy()[0]
                scores = probs.cpu().numpy()[0]

            # Map sub-word predictions back to word-level
            word_ids = encoding.word_ids(batch_index=0)
            entities: List[Dict[str, Any]] = []
            seen_words: set = set()

            for idx, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen_words:
                    continue  # skip special tokens and continuation pieces
                seen_words.add(word_id)

                pred_id = int(preds[idx])
                label = ID_TO_LABEL.get(pred_id, "O")
                score = float(scores[idx][pred_id])

                if label != "O":
                    entities.append(
                        {
                            "word": words[word_id],
                            "entity": label,
                            "score": score,
                            "word_index": word_id,
                        }
                    )

            all_results.append(entities)

        return all_results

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
        logger.info("NER model saved to %s", save_dir)

    def load_model(self, load_dir: str) -> None:
        """Load model weights and tokeniser from *load_dir*.

        Args:
            load_dir: Directory containing a saved NER model.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(load_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(load_dir)
        self.model.to(self.device)
        logger.info("NER model loaded from %s", load_dir)
