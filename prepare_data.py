"""
Biotech NLP Pipeline - Data Preparation
========================================
Downloads all biotech/life-science datasets from HuggingFace and saves
them as Parquet files in the data/ directory.

Datasets:
  - PubMedQA (pqa_labeled)   : binary classification
  - PubMedQA (pqa_artificial): RAG knowledge base
  - MedMCQA                  : multiclass + sub-classification
  - BC2GM Corpus              : biomedical NER
  - MedQA-USMLE              : RAG knowledge base
"""

import os
import sys
import warnings

import yaml

warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path="config/config.yaml"):
    """Load YAML config with explicit UTF-8 encoding."""
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def safe_load_dataset(path, name=None, split=None, **kwargs):
    """
    Wrapper around datasets.load_dataset that handles the
    trust_remote_code deprecation across library versions.

    Older versions of *datasets* do not accept trust_remote_code;
    newer versions require it for community datasets.  This wrapper
    tries with the flag first and falls back without it.
    """
    from datasets import load_dataset

    # Always try with trust_remote_code first (modern behaviour)
    try:
        ds = load_dataset(
            path,
            name=name,
            split=split,
            trust_remote_code=True,
            **kwargs,
        )
        return ds
    except TypeError:
        # Older datasets version that does not recognise the flag
        ds = load_dataset(path, name=name, split=split, **kwargs)
        return ds


# ---------------------------------------------------------------------------
# Download helpers (one per dataset)
# ---------------------------------------------------------------------------

def download_pubmedqa_labeled(data_dir):
    """Download PubMedQA pqa_labeled split."""
    print("[prepare_data] Downloading PubMedQA (pqa_labeled) ...")
    ds = safe_load_dataset("qiaojin/PubMedQA", name="pqa_labeled", split="train")
    out = os.path.join(data_dir, "pubmedqa_labeled.parquet")
    ds.to_parquet(out)
    print(f"[prepare_data]   -> saved {len(ds)} rows to {out}")
    return ds


def download_pubmedqa_artificial(data_dir):
    """Download PubMedQA pqa_artificial split."""
    print("[prepare_data] Downloading PubMedQA (pqa_artificial) ...")
    ds = safe_load_dataset("qiaojin/PubMedQA", name="pqa_artificial", split="train")
    out = os.path.join(data_dir, "pubmedqa_artificial.parquet")
    ds.to_parquet(out)
    print(f"[prepare_data]   -> saved {len(ds)} rows to {out}")
    return ds


def download_medmcqa(data_dir):
    """Download MedMCQA dataset (train split)."""
    print("[prepare_data] Downloading MedMCQA ...")
    ds = safe_load_dataset("openlifescienceai/medmcqa", split="train")
    out = os.path.join(data_dir, "medmcqa_train.parquet")
    ds.to_parquet(out)
    print(f"[prepare_data]   -> saved {len(ds)} rows to {out}")
    return ds


def download_bc2gm(data_dir):
    """Download BC2GM corpus for NER."""
    print("[prepare_data] Downloading BC2GM Corpus ...")
    ds = safe_load_dataset("bc2gm_corpus", split="train")
    out = os.path.join(data_dir, "bc2gm_train.parquet")
    ds.to_parquet(out)
    print(f"[prepare_data]   -> saved {len(ds)} rows to {out}")
    return ds


def download_medqa_usmle(data_dir):
    """Download MedQA-USMLE-4-options dataset."""
    print("[prepare_data] Downloading MedQA-USMLE-4-options ...")
    ds = safe_load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
    out = os.path.join(data_dir, "medqa_usmle_train.parquet")
    ds.to_parquet(out)
    print(f"[prepare_data]   -> saved {len(ds)} rows to {out}")
    return ds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prepare_all(config_path="config/config.yaml"):
    """Download every dataset listed in the config."""
    cfg = load_config(config_path)
    data_dir = cfg.get("paths", {}).get("data_dir", "data/")
    os.makedirs(data_dir, exist_ok=True)

    print("=" * 60)
    print("  Biotech NLP Pipeline -- Data Preparation")
    print("=" * 60)
    print(f"[prepare_data] Data directory: {os.path.abspath(data_dir)}")
    print()

    results = {}
    downloaders = [
        ("pubmedqa_labeled", download_pubmedqa_labeled),
        ("pubmedqa_artificial", download_pubmedqa_artificial),
        ("medmcqa", download_medmcqa),
        ("bc2gm", download_bc2gm),
        ("medqa_usmle", download_medqa_usmle),
    ]

    for name, fn in downloaders:
        try:
            ds = fn(data_dir)
            results[name] = len(ds)
            print(f"[prepare_data]   {name}: OK")
        except Exception as exc:
            print(f"[prepare_data]   {name}: FAILED - {exc}")
            results[name] = 0
        print()

    # Summary
    print("-" * 60)
    print("  Download Summary")
    print("-" * 60)
    for name, count in results.items():
        status = f"{count:>8,} rows" if count > 0 else "  FAILED"
        print(f"    {name:<25s} {status}")
    print("-" * 60)
    print("[prepare_data] Done.")


if __name__ == "__main__":
    config_file = "config/config.yaml"
    if len(sys.argv) > 1:
        config_file = sys.argv[1]
    prepare_all(config_file)
