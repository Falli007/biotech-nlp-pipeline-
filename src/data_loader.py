"""
Data loader module for the Biotech NLP Pipeline.

Provides ``safe_load_dataset`` (a wrapper that silences ``trust_remote_code``
deprecation warnings) and ``BiotechDataLoader`` with task-specific loading
methods for PubMedQA, MedMCQA, BC2GM, and RAG knowledge bases.
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Safe dataset wrapper
# ------------------------------------------------------------------

def safe_load_dataset(
    path: str,
    name: Optional[str] = None,
    split: Optional[str] = None,
    **kwargs: Any,
) -> Union[Dataset, DatasetDict]:
    """Load a HuggingFace dataset while suppressing ``trust_remote_code`` warnings.

    This thin wrapper around ``datasets.load_dataset`` catches the
    ``FutureWarning`` / ``DeprecationWarning`` that newer versions of the
    *datasets* library emit when ``trust_remote_code`` is not explicitly
    set.

    Args:
        path: Dataset identifier on the HuggingFace Hub (e.g.
              ``"qiaojin/PubMedQA"``).
        name: Optional dataset configuration / subset name.
        split: Optional split name (``"train"``, ``"test"``, etc.).
        **kwargs: Forwarded verbatim to ``load_dataset``.

    Returns:
        A ``Dataset`` or ``DatasetDict`` depending on whether *split*
        was provided.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*trust_remote_code.*",
            category=(FutureWarning, DeprecationWarning),  # type: ignore[arg-type]
        )
        # Explicitly pass trust_remote_code to suppress the warning at
        # the source as well.
        kwargs.setdefault("trust_remote_code", True)
        return load_dataset(path, name=name, split=split, **kwargs)


# ------------------------------------------------------------------
# BiotechDataLoader
# ------------------------------------------------------------------

class BiotechDataLoader:
    """Centralised loader for every dataset the pipeline uses.

    Each ``load_*`` method returns either a ``pandas.DataFrame`` or a
    HuggingFace ``Dataset`` object ready for downstream consumption.
    """

    def __init__(self) -> None:
        """Initialise the loader and read project configuration."""
        self.config = ConfigLoader()

    # ------------------------------------------------------------------
    # PubMedQA helpers
    # ------------------------------------------------------------------

    @staticmethod
    def flatten_pubmedqa_context(ctx: Any) -> str:
        """Flatten a PubMedQA context field into a plain string.

        PubMedQA stores each context as a dict::

            {"contexts": ["sent1", "sent2", ...], "labels": [...]}

        This helper extracts and joins the ``"contexts"`` list.  If the
        value is already a string it is returned unchanged.

        Args:
            ctx: The raw context value from the dataset.

        Returns:
            A single whitespace-joined string.
        """
        if isinstance(ctx, dict) and "contexts" in ctx:
            return " ".join(str(s) for s in ctx["contexts"])
        if isinstance(ctx, list):
            return " ".join(str(s) for s in ctx)
        return str(ctx) if ctx is not None else ""

    # ------------------------------------------------------------------
    # Task-specific loaders
    # ------------------------------------------------------------------

    def load_pubmedqa_binary(
        self, max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """Load PubMedQA *pqa_labeled* for binary (yes / no) classification.

        Rows whose ``final_decision`` is ``"maybe"`` are dropped.  Labels
        are mapped to integers: ``yes -> 1``, ``no -> 0``.

        Args:
            max_samples: If set, truncate the dataset to this many rows
                         after filtering.

        Returns:
            A DataFrame with columns ``question``, ``context``, ``label``.
        """
        cfg = self.config.get_dataset_config("pubmedqa")
        logger.info("Loading PubMedQA pqa_labeled for binary classification ...")

        ds = safe_load_dataset(
            cfg["name"],
            name=cfg.get("subset", "pqa_labeled"),
            split=cfg.get("split", "train"),
        )

        records: List[Dict[str, Any]] = []
        for row in ds:
            decision = str(row.get("final_decision", "")).strip().lower()
            if decision not in ("yes", "no"):
                continue
            context_raw = row.get("context", row.get("CONTEXTS", ""))
            context = self.flatten_pubmedqa_context(context_raw)
            question = str(row.get("question", ""))
            records.append(
                {
                    "question": question,
                    "context": context,
                    "text": f"{question} {context}",
                    "label": 1 if decision == "yes" else 0,
                }
            )

        df = pd.DataFrame(records)
        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)
        logger.info(
            "PubMedQA binary: %d samples (yes=%d, no=%d)",
            len(df),
            int((df["label"] == 1).sum()),
            int((df["label"] == 0).sum()),
        )
        return df

    def load_medmcqa_multiclass(
        self, max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """Load MedMCQA for multiclass classification by ``subject_name``.

        Each sample is labelled with one of the broad medical subjects
        (Biochemistry, Microbiology, Pharmacology, Physiology, etc.).

        Args:
            max_samples: Optional cap on the number of returned rows.

        Returns:
            A DataFrame with columns ``question``, ``subject_name``,
            ``label`` (integer-encoded), and ``label_name``.
        """
        cfg = self.config.get_dataset_config("medmcqa")
        logger.info("Loading MedMCQA for multiclass (subject_name) ...")

        ds = safe_load_dataset(cfg["name"], split=cfg.get("split", "train"))

        records: List[Dict[str, Any]] = []
        for row in ds:
            question = str(row.get("question", ""))
            subject = str(row.get("subject_name", "Unknown"))
            explanation = str(row.get("exp", ""))
            records.append(
                {
                    "question": question,
                    "explanation": explanation,
                    "text": f"{question} {explanation}".strip(),
                    "subject_name": subject,
                }
            )

        df = pd.DataFrame(records)
        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)

        # Integer-encode the subject labels
        unique_subjects = sorted(df["subject_name"].unique())
        subject_to_id = {s: i for i, s in enumerate(unique_subjects)}
        df["label"] = df["subject_name"].map(subject_to_id)
        df["label_name"] = df["subject_name"]

        logger.info(
            "MedMCQA multiclass: %d samples, %d subjects",
            len(df),
            len(unique_subjects),
        )
        return df

    def load_bc2gm_ner(
        self, max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """Load the BC2GM corpus for gene-mention NER.

        The dataset columns are ``tokens`` (list of strings) and
        ``ner_tags`` (list of integers: 0 = O, 1 = B-Gene, 2 = I-Gene).

        Args:
            max_samples: Optional cap on the number of returned rows.

        Returns:
            A DataFrame with columns ``tokens`` and ``ner_tags``.
        """
        cfg = self.config.get_dataset_config("bc2gm")
        logger.info("Loading BC2GM corpus for NER ...")

        try:
            ds = safe_load_dataset(
                cfg["name"],
                name=cfg.get("subset"),
                split=cfg.get("split", "train"),
            )
        except Exception:
            # Fallback: try loading without subset
            logger.warning(
                "Failed with subset=%s, retrying without subset ...",
                cfg.get("subset"),
            )
            ds = safe_load_dataset(cfg["name"], split=cfg.get("split", "train"))

        records: List[Dict[str, Any]] = []
        for row in ds:
            tokens = row.get("tokens", [])
            ner_tags = row.get("ner_tags", [])
            if tokens and ner_tags and len(tokens) == len(ner_tags):
                records.append({"tokens": tokens, "ner_tags": ner_tags})

        df = pd.DataFrame(records)
        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)

        logger.info("BC2GM NER: %d samples loaded", len(df))
        return df

    def load_medmcqa_topics(
        self, max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """Load MedMCQA for sub-classification by ``topic_name``.

        This is a finer-grained classification compared to
        ``load_medmcqa_multiclass`` which uses ``subject_name``.

        Args:
            max_samples: Optional cap on the number of returned rows.

        Returns:
            A DataFrame with columns ``question``, ``subject_name``,
            ``topic_name``, ``label``, and ``label_name``.
        """
        cfg = self.config.get_dataset_config("medmcqa")
        logger.info("Loading MedMCQA for sub-classification (topic_name) ...")

        ds = safe_load_dataset(cfg["name"], split=cfg.get("split", "train"))

        records: List[Dict[str, Any]] = []
        for row in ds:
            question = str(row.get("question", ""))
            subject = str(row.get("subject_name", "Unknown"))
            topic = str(row.get("topic_name", "Unknown"))
            explanation = str(row.get("exp", ""))
            records.append(
                {
                    "question": question,
                    "explanation": explanation,
                    "text": f"{question} {explanation}".strip(),
                    "subject_name": subject,
                    "topic_name": topic,
                }
            )

        df = pd.DataFrame(records)
        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)

        # Integer-encode the topic labels
        unique_topics = sorted(df["topic_name"].unique())
        topic_to_id = {t: i for i, t in enumerate(unique_topics)}
        df["label"] = df["topic_name"].map(topic_to_id)
        df["label_name"] = df["topic_name"]

        logger.info(
            "MedMCQA topics: %d samples, %d topics",
            len(df),
            len(unique_topics),
        )
        return df

    def load_rag_knowledge(
        self, max_samples: Optional[int] = None
    ) -> pd.DataFrame:
        """Load a combined knowledge base from PubMedQA + MedQA-USMLE.

        The resulting DataFrame has columns ``text`` and ``source``.
        PubMedQA *pqa_artificial* provides question-context pairs and
        MedQA-USMLE provides question-answer pairs.

        Args:
            max_samples: Optional cap on the total number of documents.

        Returns:
            A DataFrame suitable for building a FAISS retrieval index.
        """
        logger.info("Loading RAG knowledge base (PubMedQA + MedQA) ...")
        documents: List[Dict[str, str]] = []

        # --- PubMedQA pqa_artificial ---
        try:
            pubmed_cfg = self.config.get_dataset_config("pubmedqa_artificial")
            ds_pubmed = safe_load_dataset(
                pubmed_cfg["name"],
                name=pubmed_cfg.get("subset", "pqa_artificial"),
                split=pubmed_cfg.get("split", "train"),
            )
            for row in ds_pubmed:
                question = str(row.get("question", ""))
                context_raw = row.get("context", row.get("CONTEXTS", ""))
                context = self.flatten_pubmedqa_context(context_raw)
                long_answer = str(row.get("long_answer", ""))
                text = f"{question} {context} {long_answer}".strip()
                if text:
                    documents.append({"text": text, "source": "pubmedqa"})
            logger.info(
                "PubMedQA artificial: %d documents",
                sum(1 for d in documents if d["source"] == "pubmedqa"),
            )
        except Exception as exc:
            logger.warning("Could not load PubMedQA artificial: %s", exc)

        # --- MedQA-USMLE ---
        try:
            medqa_cfg = self.config.get_dataset_config("medqa")
            ds_medqa = safe_load_dataset(
                medqa_cfg["name"],
                name=medqa_cfg.get("subset"),
                split=medqa_cfg.get("split", "train"),
            )
            for row in ds_medqa:
                question = str(row.get("question", ""))
                answer = str(row.get("answer", ""))
                text = f"{question} {answer}".strip()
                if text:
                    documents.append({"text": text, "source": "medqa"})
            logger.info(
                "MedQA-USMLE: %d documents",
                sum(1 for d in documents if d["source"] == "medqa"),
            )
        except Exception as exc:
            logger.warning("Could not load MedQA-USMLE: %s", exc)

        df = pd.DataFrame(documents)
        if max_samples is not None and len(df) > max_samples:
            df = df.head(max_samples)

        logger.info("RAG knowledge base: %d total documents", len(df))
        return df

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def dataset_to_dataframe(ds: Dataset) -> pd.DataFrame:
        """Convert a HuggingFace ``Dataset`` to a ``pandas.DataFrame``.

        Args:
            ds: A HuggingFace ``Dataset`` object.

        Returns:
            An equivalent pandas DataFrame.
        """
        return ds.to_pandas()

    def get_label_mappings(self, task: str = "binary") -> Dict[int, str]:
        """Return human-readable label mappings for a given task.

        Args:
            task: One of ``binary``, ``multiclass``, ``ner``.

        Returns:
            A dict mapping integer labels to string names.
        """
        mappings: Dict[str, Dict[int, str]] = {
            "binary": {0: "no", 1: "yes"},
            "ner": {0: "O", 1: "B-GENE", 2: "I-GENE"},
        }
        if task in mappings:
            return mappings[task]
        # For multiclass / topics, need to load data first
        logger.warning(
            "Label mapping for task '%s' requires loading data first.", task
        )
        return {}
