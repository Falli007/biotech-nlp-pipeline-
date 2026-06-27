"""
Configuration loader module for the Biotech NLP Pipeline.

Provides a singleton ConfigLoader class that reads project configuration
from config/config.yaml and exposes typed accessors for model names,
dataset configurations, and training parameters.
"""

import os
import logging
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class ConfigLoader:
    """Singleton configuration loader that reads from config/config.yaml.

    The config file is located relative to the project root (two levels
    above this source file).  All accessor methods fall back to sensible
    defaults so the pipeline can operate even without a YAML file on disk.
    """

    _instance: Optional["ConfigLoader"] = None
    _config: Dict[str, Any] = {}
    _loaded: bool = False

    def __new__(cls) -> "ConfigLoader":
        """Enforce the singleton pattern -- only one instance ever exists."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        """Load config on first instantiation; subsequent calls are no-ops."""
        if not ConfigLoader._loaded:
            self._load_config()
            ConfigLoader._loaded = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_config_path(self) -> str:
        """Return the absolute path to config/config.yaml."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(base_dir, "config", "config.yaml")

    def _load_config(self) -> None:
        """Read and parse the YAML configuration file.

        If the file is missing or malformed the loader logs a warning and
        continues with an empty config dict so that callers relying on
        defaults still work.
        """
        config_path = self._get_config_path()
        try:
            with open(config_path, "r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh)
                ConfigLoader._config = loaded if isinstance(loaded, dict) else {}
                logger.info("Configuration loaded from %s", config_path)
        except FileNotFoundError:
            logger.warning(
                "Config file not found at %s -- using defaults.", config_path
            )
            ConfigLoader._config = {}
        except yaml.YAMLError as exc:
            logger.error("Failed to parse config YAML: %s", exc)
            ConfigLoader._config = {}
        except OSError as exc:
            logger.error("OS error reading config file: %s", exc)
            ConfigLoader._config = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a top-level config value by *key*.

        Args:
            key: Dot-separated path into the config dict (e.g.
                 ``"models.classifier"``).
            default: Value returned when the key is absent.

        Returns:
            The config value, or *default*.
        """
        keys = key.split(".")
        value: Any = ConfigLoader._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def get_model_name(self, task: str = "classifier") -> str:
        """Return the HuggingFace model identifier for a given *task*.

        Supported tasks and their defaults:
            - classifier: microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext
            - ner_train: dmis-lab/biobert-v1.1
            - ner_production: d4data/biomedical-ner-all
            - embeddings: sentence-transformers/all-MiniLM-L6-v2
            - generator: google/flan-t5-base
            - faithfulness: cross-encoder/nli-deberta-v3-base

        Args:
            task: One of the supported task keys.

        Returns:
            A HuggingFace model name string.
        """
        defaults: Dict[str, str] = {
            "classifier": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
            "multiclass": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
            "sub_classifier": "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext",
            "ner_train": "dmis-lab/biobert-v1.1",
            "ner_production": "d4data/biomedical-ner-all",
            "embeddings": "sentence-transformers/all-MiniLM-L6-v2",
            "generator": "google/flan-t5-base",
            "faithfulness": "cross-encoder/nli-deberta-v3-base",
        }
        configured = self.get(f"models.{task}")
        if configured is not None:
            return str(configured)
        return defaults.get(task, defaults["classifier"])

    def get_dataset_config(self, dataset: str = "pubmedqa") -> Dict[str, Any]:
        """Return dataset-specific configuration.

        Args:
            dataset: Dataset key -- one of ``pubmedqa``, ``medmcqa``,
                     ``bc2gm``, ``medqa``.

        Returns:
            A dict with at least ``name`` and ``split`` keys.
        """
        defaults: Dict[str, Dict[str, Any]] = {
            "pubmedqa": {
                "name": "qiaojin/PubMedQA",
                "subset": "pqa_labeled",
                "split": "train",
                "context_field": "context",
                "label_field": "final_decision",
            },
            "pubmedqa_artificial": {
                "name": "qiaojin/PubMedQA",
                "subset": "pqa_artificial",
                "split": "train",
            },
            "medmcqa": {
                "name": "openlifescienceai/medmcqa",
                "split": "train",
                "subject_field": "subject_name",
                "topic_field": "topic_name",
            },
            "bc2gm": {
                "name": "bigbio/bc2gm_corpus",
                "subset": "bc2gm_corpus_bigbio_kb",
                "split": "train",
                "token_field": "tokens",
                "tag_field": "ner_tags",
            },
            "medqa": {
                "name": "bigbio/med_qa",
                "subset": "med_qa_en_bigbio_qa",
                "split": "train",
            },
        }
        configured = self.get(f"datasets.{dataset}")
        if isinstance(configured, dict):
            merged = {**defaults.get(dataset, {}), **configured}
            return merged
        return defaults.get(dataset, {"name": dataset, "split": "train"})

    def get_training_params(self, task: str = "classifier") -> Dict[str, Any]:
        """Return training hyper-parameters for the specified *task*.

        Args:
            task: One of ``classifier``, ``multiclass``, ``ner``,
                  ``sub_classifier``.

        Returns:
            A dict containing ``epochs``, ``batch_size``, ``learning_rate``,
            ``max_length``, and ``warmup_steps``.
        """
        defaults: Dict[str, Dict[str, Any]] = {
            "classifier": {
                "epochs": 5,
                "batch_size": 16,
                "learning_rate": 2e-5,
                "max_length": 512,
                "warmup_steps": 100,
                "weight_decay": 0.01,
            },
            "multiclass": {
                "epochs": 5,
                "batch_size": 16,
                "learning_rate": 2e-5,
                "max_length": 512,
                "warmup_steps": 200,
                "weight_decay": 0.01,
            },
            "ner": {
                "epochs": 5,
                "batch_size": 16,
                "learning_rate": 3e-5,
                "max_length": 256,
                "warmup_steps": 100,
                "weight_decay": 0.01,
            },
            "sub_classifier": {
                "epochs": 5,
                "batch_size": 16,
                "learning_rate": 2e-5,
                "max_length": 512,
                "warmup_steps": 150,
                "weight_decay": 0.01,
            },
        }
        configured = self.get(f"training.{task}")
        if isinstance(configured, dict):
            merged = {**defaults.get(task, defaults["classifier"]), **configured}
            return merged
        return defaults.get(task, defaults["classifier"])

    def reload(self) -> None:
        """Force-reload the configuration from disk."""
        ConfigLoader._loaded = False
        self._load_config()
        ConfigLoader._loaded = True

    def as_dict(self) -> Dict[str, Any]:
        """Return the full raw configuration dictionary."""
        return dict(ConfigLoader._config)
