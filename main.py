"""
Biotech NLP Pipeline - CLI Entry Point
=======================================
Provides a unified command-line interface for every stage of the
biotech NLP pipeline: data preparation, training (binary, multiclass,
NER, sub-classification), RAG, evaluation, visualization, and the
Django web application.

Usage:
    python main.py <command> [options]

Examples:
    python main.py prepare
    python main.py train-binary --epochs 3
    python main.py all
    python main.py webapp --port 8080
"""

import argparse
import os
import sys
import time

import yaml


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def load_config(path="config/config.yaml"):
    """Load pipeline configuration (UTF-8, safe_load)."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ---------------------------------------------------------------------------
# Banner
# ---------------------------------------------------------------------------

def print_banner():
    print()
    print("=" * 60)
    print("  Biotech NLP Pipeline")
    print("  Domain: Biotechnology / Life Sciences")
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# Sub-command handlers
# ---------------------------------------------------------------------------

def cmd_prepare(args, cfg):
    """Download and prepare all datasets."""
    print("[main] Stage: Data Preparation")
    print("-" * 40)
    from prepare_data import prepare_all

    prepare_all(args.config)
    print("[main] Data preparation complete.")


def cmd_train_binary(args, cfg):
    """Train binary classifier on PubMedQA."""
    print("[main] Stage: Binary Classification Training")
    print("-" * 40)
    try:
        from src.binary_classification import train_binary
    except ImportError:
        print("[main] ERROR: src/binary_classification.py not found.")
        print("[main] Please implement the binary classification module.")
        return

    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    if args.lr:
        overrides["learning_rate"] = args.lr

    train_binary(cfg, **overrides)
    print("[main] Binary classification training complete.")


def cmd_train_multiclass(args, cfg):
    """Train multiclass classifier on MedMCQA subjects."""
    print("[main] Stage: Multiclass Classification Training")
    print("-" * 40)
    try:
        from src.multiclass_classification import train_multiclass
    except ImportError:
        print("[main] ERROR: src/multiclass_classification.py not found.")
        print("[main] Please implement the multiclass classification module.")
        return

    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    if args.lr:
        overrides["learning_rate"] = args.lr

    train_multiclass(cfg, **overrides)
    print("[main] Multiclass classification training complete.")


def cmd_train_ner(args, cfg):
    """Train NER model on BC2GM corpus."""
    print("[main] Stage: NER Training")
    print("-" * 40)
    try:
        from src.ner import train_ner
    except ImportError:
        print("[main] ERROR: src/ner.py not found.")
        print("[main] Please implement the NER module.")
        return

    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    if args.lr:
        overrides["learning_rate"] = args.lr

    train_ner(cfg, **overrides)
    print("[main] NER training complete.")


def cmd_train_sub(args, cfg):
    """Train sub-classifier on MedMCQA topics."""
    print("[main] Stage: Sub-Classification Training")
    print("-" * 40)
    try:
        from src.sub_classification import train_sub
    except ImportError:
        print("[main] ERROR: src/sub_classification.py not found.")
        print("[main] Please implement the sub-classification module.")
        return

    overrides = {}
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.batch_size:
        overrides["batch_size"] = args.batch_size
    if args.lr:
        overrides["learning_rate"] = args.lr

    train_sub(cfg, **overrides)
    print("[main] Sub-classification training complete.")


def cmd_rag(args, cfg):
    """Build knowledge base and run RAG pipeline."""
    print("[main] Stage: Retrieval-Augmented Generation")
    print("-" * 40)
    try:
        from src.rag_pipeline import run_rag
    except ImportError:
        print("[main] ERROR: src/rag_pipeline.py not found.")
        print("[main] Please implement the RAG pipeline module.")
        return

    run_rag(cfg)
    print("[main] RAG pipeline complete.")


def cmd_evaluate(args, cfg):
    """Run evaluation across all trained models."""
    print("[main] Stage: Evaluation")
    print("-" * 40)
    try:
        from src.evaluation import run_evaluation
    except ImportError:
        print("[main] ERROR: src/evaluation.py not found.")
        print("[main] Please implement the evaluation module.")
        return

    run_evaluation(cfg)
    print("[main] Evaluation complete.")


def cmd_visualize(args, cfg):
    """Generate all plots and visualizations."""
    print("[main] Stage: Visualization")
    print("-" * 40)
    try:
        from src.visualization import generate_visualizations
    except ImportError:
        print("[main] ERROR: src/visualization.py not found.")
        print("[main] Please implement the visualization module.")
        return

    generate_visualizations(cfg)
    print("[main] Visualization complete.")


def cmd_all(args, cfg):
    """Run the full pipeline end-to-end."""
    print("[main] Running FULL pipeline")
    print("=" * 60)

    stages = [
        ("prepare", cmd_prepare),
        ("train-binary", cmd_train_binary),
        ("train-multiclass", cmd_train_multiclass),
        ("train-ner", cmd_train_ner),
        ("train-sub", cmd_train_sub),
        ("rag", cmd_rag),
        ("evaluate", cmd_evaluate),
        ("visualize", cmd_visualize),
    ]

    total_start = time.time()
    for name, handler in stages:
        print()
        print(f">> Stage: {name}")
        stage_start = time.time()
        try:
            handler(args, cfg)
        except Exception as exc:
            print(f"[main] Stage '{name}' failed: {exc}")
        elapsed = time.time() - stage_start
        print(f"[main] Stage '{name}' finished in {elapsed:.1f}s")

    total = time.time() - total_start
    print()
    print("=" * 60)
    print(f"[main] Full pipeline completed in {total:.1f}s")
    print("=" * 60)


def cmd_webapp(args, cfg):
    """Launch the Django web application."""
    print("[main] Stage: Web Application")
    print("-" * 40)

    host = args.host or cfg.get("webapp", {}).get("host", "0.0.0.0")
    port = args.port or cfg.get("webapp", {}).get("port", 8000)

    print(f"[main] Starting Django app on {host}:{port} ...")

    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "webapp.settings")
    try:
        from django.core.management import execute_from_command_line

        execute_from_command_line(["manage.py", "runserver", f"{host}:{port}"])
    except ImportError:
        print("[main] ERROR: Django is not installed or webapp/ is missing.")
        print("[main] Install with: pip install django djangorestframework")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="biotech-nlp-pipeline",
        description="Biotech NLP Pipeline - CLI runner for all pipeline stages.",
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML config file (default: config/config.yaml)",
    )

    subs = parser.add_subparsers(dest="command", help="Pipeline stage to run")

    # --- prepare ---
    subs.add_parser("prepare", help="Download and prepare all datasets")

    # --- training commands share common flags ---
    for name, help_text in [
        ("train-binary", "Train binary classifier (PubMedQA)"),
        ("train-multiclass", "Train multiclass classifier (MedMCQA subjects)"),
        ("train-ner", "Train NER model (BC2GM corpus)"),
        ("train-sub", "Train sub-classifier (MedMCQA topics)"),
    ]:
        sp = subs.add_parser(name, help=help_text)
        sp.add_argument("--epochs", type=int, default=None, help="Override training epochs")
        sp.add_argument("--batch-size", type=int, default=None, dest="batch_size",
                        help="Override batch size")
        sp.add_argument("--lr", type=float, default=None, help="Override learning rate")

    # --- rag ---
    subs.add_parser("rag", help="Build knowledge base and run RAG pipeline")

    # --- evaluate ---
    subs.add_parser("evaluate", help="Run evaluation across all models")

    # --- visualize ---
    subs.add_parser("visualize", help="Generate plots and visualizations")

    # --- all ---
    sp_all = subs.add_parser("all", help="Run the full pipeline end-to-end")
    sp_all.add_argument("--epochs", type=int, default=None)
    sp_all.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    sp_all.add_argument("--lr", type=float, default=None)

    # --- webapp ---
    sp_web = subs.add_parser("webapp", help="Launch the Django web application")
    sp_web.add_argument("--host", default=None, help="Bind host (default from config)")
    sp_web.add_argument("--port", type=int, default=None, help="Bind port (default from config)")

    return parser


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

DISPATCH = {
    "prepare": cmd_prepare,
    "train-binary": cmd_train_binary,
    "train-multiclass": cmd_train_multiclass,
    "train-ner": cmd_train_ner,
    "train-sub": cmd_train_sub,
    "rag": cmd_rag,
    "evaluate": cmd_evaluate,
    "visualize": cmd_visualize,
    "all": cmd_all,
    "webapp": cmd_webapp,
}


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    print_banner()

    cfg = load_config(args.config)
    print(f"[main] Config loaded from: {args.config}")
    print(f"[main] Project: {cfg['project']['name']} v{cfg['project']['version']}")
    print(f"[main] Domain:  {cfg['project']['domain']}")
    print()

    handler = DISPATCH.get(args.command)
    if handler is None:
        print(f"[main] Unknown command: {args.command}")
        parser.print_help()
        sys.exit(1)

    handler(args, cfg)


if __name__ == "__main__":
    main()
