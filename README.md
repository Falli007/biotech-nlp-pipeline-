# Biotech NLP Pipeline

A production-grade NLP pipeline for biotechnology and life sciences, covering
binary classification, multiclass classification, named entity recognition (NER),
sub-classification, and retrieval-augmented generation (RAG).

Built on transformer models pretrained on biomedical corpora (BiomedBERT, BioBERT)
and evaluated with domain-specific metrics.

---

## Architecture

```
                        +------------------+
                        |   prepare_data   |
                        | (HuggingFace DL) |
                        +--------+---------+
                                 |
               +-----------------+-----------------+
               |                 |                 |
        +------v------+  +------v------+  +-------v-------+
        |  PubMedQA   |  |   MedMCQA   |  |   BC2GM / QA  |
        |  (labeled)  |  |  (subjects  |  |   (NER tags   |
        |             |  |   & topics) |  |    & USMLE)   |
        +------+------+  +------+------+  +-------+-------+
               |                 |                 |
     +---------v--+   +--+------v------+--+   +----v------+
     | Binary     |   | Multi | Sub-  |  |   | NER       |
     | Classifier |   | class | class |  |   | (BioBERT) |
     | (BiomedBERT|   | ifier | ifier |  |   +-----------+
     +------------+   +-------+-------+  |
                                         |
                              +----------v-----------+
                              |    RAG Pipeline       |
                              | Embed -> FAISS ->     |
                              | Retrieve -> Flan-T5   |
                              +----------+-----------+
                                         |
                              +----------v-----------+
                              |     Evaluation        |
                              | F1 / ROUGE / BERTScore|
                              | NLI Faithfulness      |
                              +----------+-----------+
                                         |
                              +----------v-----------+
                              |   Visualization       |
                              | Confusion matrices,   |
                              | word clouds, metrics   |
                              +----------+-----------+
                                         |
                              +----------v-----------+
                              |   Django Web App      |
                              |   REST API + UI       |
                              +----------------------+
```

---

## Datasets

| Dataset | Task | Source | Size | Key Fields |
|---------|------|--------|------|------------|
| PubMedQA (pqa_labeled) | Binary classification | `qiaojin/PubMedQA` | ~1,000 | question, context, final_decision (yes/no/maybe) |
| MedMCQA | Multiclass classification | `openlifescienceai/medmcqa` | ~194,000 | question, subject_name, cop (correct option) |
| BC2GM Corpus | Named Entity Recognition | `bc2gm_corpus` | ~15,000 sentences | tokens, ner_tags (BIO gene mentions) |
| MedMCQA (topics) | Sub-classification | `openlifescienceai/medmcqa` | ~194,000 | question, topic_name |
| PubMedQA (pqa_artificial) | RAG knowledge base | `qiaojin/PubMedQA` | ~211,000 | question, context, long_answer |
| MedQA-USMLE | RAG knowledge base | `GBaker/MedQA-USMLE-4-options` | ~12,000 | question, options, answer |

---

## Models

| Role | Model | Description |
|------|-------|-------------|
| Classification backbone | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` | BERT pretrained on PubMed abstracts + PMC full text |
| NER fine-tuning | `dmis-lab/biobert-v1.1` | BioBERT v1.1 pretrained on PubMed |
| NER production | `d4data/biomedical-ner-all` | Pre-fine-tuned NER for genes, diseases, chemicals, species |
| Embeddings (RAG) | `sentence-transformers/all-MiniLM-L6-v2` | Lightweight sentence embeddings for retrieval |
| Generator (RAG) | `google/flan-t5-base` | Seq2seq model for answer generation |
| Evaluator (RAG) | `cross-encoder/nli-deberta-v3-base` | NLI cross-encoder for faithfulness scoring |

---

## Project Structure

```
biotech-nlp-pipeline-2026/
|-- config/
|   +-- config.yaml              # Pipeline configuration
|-- src/
|   |-- __init__.py
|   |-- binary_classification.py  # Binary classifier (PubMedQA)
|   |-- multiclass_classification.py  # Multiclass classifier (MedMCQA)
|   |-- ner.py                    # Named entity recognition (BC2GM)
|   |-- sub_classification.py     # Sub-classifier (MedMCQA topics)
|   |-- rag_pipeline.py           # RAG: embed, index, retrieve, generate
|   |-- evaluation.py             # Metrics and evaluation
|   +-- visualization.py          # Plots and figures
|-- webapp/
|   |-- settings.py               # Django settings
|   |-- urls.py                   # URL routing
|   |-- wsgi.py                   # WSGI entry point
|   +-- api/                      # REST API views
|-- notebooks/
|   |-- 01_data_exploration.ipynb
|   |-- 02_binary_classification.ipynb
|   |-- 03_multiclass_classification.ipynb
|   |-- 04_ner.ipynb
|   |-- 05_sub_classification.ipynb
|   |-- 06_rag_pipeline.ipynb
|   +-- 07_evaluation_dashboard.ipynb
|-- tests/
|   |-- test_data.py
|   |-- test_models.py
|   +-- test_pipeline.py
|-- data/                         # Downloaded datasets (git-ignored)
|-- outputs/                      # Models, logs, figures (git-ignored)
|-- .github/workflows/ci.yml     # GitHub Actions CI
|-- Dockerfile                    # Multi-stage Docker build
|-- requirements.txt              # Python dependencies
|-- prepare_data.py               # Dataset download script
|-- main.py                       # CLI entry point
|-- .gitignore
+-- README.md
```

---

## Installation

### Prerequisites

- Python 3.11+
- pip
- (Optional) NVIDIA GPU with CUDA for accelerated training

### Setup

```bash
# Clone the repository
git clone https://github.com/your-org/biotech-nlp-pipeline-2026.git
cd biotech-nlp-pipeline-2026

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Linux/macOS
venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt

# Download spaCy model (optional, for preprocessing)
python -m spacy download en_core_web_sm
```

---

## Usage

### CLI Commands

```bash
# Download all datasets
python main.py prepare

# Train individual models
python main.py train-binary --epochs 5 --batch-size 16 --lr 2e-5
python main.py train-multiclass --epochs 3
python main.py train-ner --epochs 5
python main.py train-sub --epochs 3

# Run RAG pipeline
python main.py rag

# Evaluate all models
python main.py evaluate

# Generate visualizations
python main.py visualize

# Run everything end-to-end
python main.py all

# Launch the web application
python main.py webapp --host 0.0.0.0 --port 8000
```

### Notebooks

| Notebook | Description |
|----------|-------------|
| `01_data_exploration.ipynb` | Dataset statistics, distributions, and biotech term analysis |
| `02_binary_classification.ipynb` | PubMedQA yes/no/maybe classification walkthrough |
| `03_multiclass_classification.ipynb` | MedMCQA subject classification with BiomedBERT |
| `04_ner.ipynb` | BC2GM gene mention NER with BioBERT |
| `05_sub_classification.ipynb` | Fine-grained topic classification |
| `06_rag_pipeline.ipynb` | End-to-end RAG: embedding, retrieval, generation |
| `07_evaluation_dashboard.ipynb` | Interactive evaluation metrics and visualizations |

---

## Results

### Binary Classification (PubMedQA)

| Metric | Score |
|--------|-------|
| Accuracy | -- |
| F1 (macro) | -- |
| Precision | -- |
| Recall | -- |

### Multiclass Classification (MedMCQA Subjects)

| Metric | Score |
|--------|-------|
| Accuracy | -- |
| F1 (weighted) | -- |
| Top-3 Accuracy | -- |

### Named Entity Recognition (BC2GM)

| Metric | Score |
|--------|-------|
| Entity F1 | -- |
| Entity Precision | -- |
| Entity Recall | -- |

### RAG Pipeline

| Metric | Score |
|--------|-------|
| ROUGE-L | -- |
| BERTScore F1 | -- |
| Faithfulness (NLI) | -- |
| Retrieval Recall@5 | -- |

---

## Docker

```bash
# Build the image
docker build -t biotech-nlp-pipeline:latest .

# Run the web application
docker run -p 8000:8000 biotech-nlp-pipeline:latest

# Run with GPU support (requires nvidia-docker)
docker run --gpus all -p 8000:8000 biotech-nlp-pipeline:latest

# Run a specific pipeline stage
docker run biotech-nlp-pipeline:latest python main.py prepare
```

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Write tests for your changes
4. Ensure linting passes (`flake8 . && black --check .`)
5. Commit your changes (`git commit -m "Add your feature"`)
6. Push to the branch (`git push origin feature/your-feature`)
7. Open a Pull Request

Please follow the existing code style and include docstrings for all public functions.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
