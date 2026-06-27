"""
Visualization module for the Biotech NLP Pipeline.

Provides plotting functions for classification metrics, NER results,
RAG evaluation scores, and model comparison.  All functions use the
matplotlib ``Agg`` backend to avoid display issues in headless
environments.
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Force non-interactive backend before importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

logger = logging.getLogger(__name__)

# Consistent styling
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11


# ------------------------------------------------------------------
# Classification plots
# ------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = "Blues",
    normalize: bool = False,
) -> plt.Figure:
    """Plot a confusion matrix as a heatmap.

    Args:
        cm: Confusion matrix array (n_classes x n_classes).
        class_names: List of class label names.
        title: Plot title.
        save_path: If provided, save the figure to this path.
        figsize: Figure dimensions.
        cmap: Matplotlib colormap name.
        normalize: If ``True`` normalise rows to percentages.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    if normalize:
        # Normalise each row by its sum (avoid division by zero)
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums == 0, 1, row_sums)
        cm_display = cm.astype(float) / row_sums
        fmt = ".2f"
    else:
        cm_display = cm
        fmt = "d"

    # Draw heatmap with annotations
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        linecolor="gray",
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", save_path)

    return fig


def plot_classification_metrics(
    metrics: Dict[str, float],
    title: str = "Classification Metrics",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Plot a bar chart of classification metrics.

    Args:
        metrics: Dict mapping metric names to float values
                 (e.g. ``{"accuracy": 0.92, "f1": 0.89}``).
        title: Plot title.
        save_path: If provided, save the figure to this path.
        figsize: Figure dimensions.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Filter to numeric metrics only
    metric_names = []
    metric_values = []
    for name, value in metrics.items():
        if isinstance(value, (int, float)):
            metric_names.append(name)
            metric_values.append(float(value))

    # Colour palette
    colors = sns.color_palette("viridis", len(metric_names))

    bars = ax.bar(metric_names, metric_values, color=colors, edgecolor="white")

    # Add value labels on top of each bar
    for bar, val in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    ax.set_ylim(0, max(metric_values) * 1.15 if metric_values else 1.0)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticklabels(metric_names, rotation=30, ha="right")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Classification metrics plot saved to %s", save_path)

    return fig


# ------------------------------------------------------------------
# NER plots
# ------------------------------------------------------------------

def plot_ner_metrics(
    metrics: Dict[str, float],
    title: str = "NER Evaluation Metrics",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    """Plot NER evaluation metrics (precision, recall, F1, accuracy).

    Args:
        metrics: Dict with NER metric values (from ``compute_ner_metrics``).
        title: Plot title.
        save_path: Optional file path to save the figure.
        figsize: Figure dimensions.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Standard NER metric keys
    ner_keys = ["precision", "recall", "f1", "accuracy"]
    names = [k for k in ner_keys if k in metrics]
    values = [metrics[k] for k in names]

    # Use a distinct colour per metric
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]
    bars = ax.bar(
        names,
        values,
        color=colors[: len(names)],
        edgecolor="white",
        width=0.5,
    )

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )

    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("NER metrics plot saved to %s", save_path)

    return fig


# ------------------------------------------------------------------
# RAG plots
# ------------------------------------------------------------------

def plot_rag_metrics(
    metrics: Dict[str, Any],
    title: str = "RAG Evaluation Metrics",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """Plot RAG evaluation metrics (BERTScore, ROUGE, faithfulness, etc.).

    Expects a nested dict structure like::

        {
            "bertscore": {"precision": ..., "recall": ..., "f1": ...},
            "rouge": {"rouge1": {"fmeasure": ...}, ...},
            "faithfulness": {"mean_faithfulness": ...},
            "relevancy": {"mean_relevancy": ...},
            "context_precision": {"mean_precision": ...},
            "context_recall": {"mean_recall": ...},
        }

    Args:
        metrics: Nested dict of RAG metrics.
        title: Plot title.
        save_path: Optional file path to save the figure.
        figsize: Figure dimensions.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Flatten the nested structure into plottable name-value pairs
    names: List[str] = []
    values: List[float] = []

    # BERTScore
    if "bertscore" in metrics:
        bs = metrics["bertscore"]
        for key in ("precision", "recall", "f1"):
            if key in bs:
                names.append(f"BERTScore-{key}")
                values.append(float(bs[key]))

    # ROUGE
    if "rouge" in metrics:
        rg = metrics["rouge"]
        for rouge_key in ("rouge1", "rouge2", "rougeL"):
            if rouge_key in rg and "fmeasure" in rg[rouge_key]:
                names.append(f"{rouge_key}-F")
                values.append(float(rg[rouge_key]["fmeasure"]))

    # Faithfulness
    if "faithfulness" in metrics:
        val = metrics["faithfulness"].get("mean_faithfulness", 0.0)
        names.append("Faithfulness")
        values.append(float(val))

    # Answer relevancy
    if "relevancy" in metrics:
        val = metrics["relevancy"].get("mean_relevancy", 0.0)
        names.append("Relevancy")
        values.append(float(val))

    # Context precision / recall
    if "context_precision" in metrics:
        val = metrics["context_precision"].get("mean_precision", 0.0)
        names.append("Ctx-Precision")
        values.append(float(val))
    if "context_recall" in metrics:
        val = metrics["context_recall"].get("mean_recall", 0.0)
        names.append("Ctx-Recall")
        values.append(float(val))

    if not names:
        logger.warning("No plottable RAG metrics found.")
        return fig

    # Colour palette
    colors = sns.color_palette("coolwarm", len(names))

    bars = ax.bar(names, values, color=colors, edgecolor="white")

    # Value labels
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9,
        )

    ax.set_ylim(0, max(values) * 1.15 if values else 1.0)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("RAG metrics plot saved to %s", save_path)

    return fig


# ------------------------------------------------------------------
# Training comparison
# ------------------------------------------------------------------

def plot_training_comparison(
    histories: Dict[str, List[Dict[str, float]]],
    metric: str = "train_loss",
    title: str = "Training Comparison",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 6),
) -> plt.Figure:
    """Plot a training metric across multiple models for comparison.

    Args:
        histories: Dict mapping model names to their training history
                   (list of per-epoch metric dicts).
        metric: Which metric to plot (e.g. ``"train_loss"``,
                ``"val_f1"``).
        title: Plot title.
        save_path: Optional file path to save the figure.
        figsize: Figure dimensions.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Distinct colours and markers for each model
    colors = sns.color_palette("husl", len(histories))
    markers = ["o", "s", "^", "D", "v", "p", "*", "h"]

    for i, (model_name, history) in enumerate(histories.items()):
        epochs = [h.get("epoch", j + 1) for j, h in enumerate(history)]
        values = [h.get(metric, 0.0) for h in history]

        ax.plot(
            epochs,
            values,
            marker=markers[i % len(markers)],
            color=colors[i],
            label=model_name,
            linewidth=2,
            markersize=6,
        )

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Training comparison plot saved to %s", save_path)

    return fig
