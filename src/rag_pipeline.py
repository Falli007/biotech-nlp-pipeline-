"""
Retrieval-Augmented Generation (RAG) pipeline for the Biotech NLP Pipeline.

Combines dense retrieval (SentenceTransformer + FAISS) with generative
answering (Flan-T5) to answer biomedical questions grounded in a
knowledge base built from PubMedQA and MedQA-USMLE.
"""

import logging
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from src.config_loader import ConfigLoader

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Document chunking
# ------------------------------------------------------------------

class DocumentChunker:
    """Split long documents into overlapping chunks for indexing.

    Uses a simple word-boundary approach that respects ``chunk_size``
    (in words) and ``chunk_overlap`` (in words).
    """

    def __init__(
        self,
        chunk_size: int = 256,
        chunk_overlap: int = 64,
    ) -> None:
        """Initialise the chunker.

        Args:
            chunk_size: Maximum number of words per chunk.
            chunk_overlap: Number of overlapping words between adjacent
                           chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str) -> List[str]:
        """Split *text* into overlapping word-level chunks.

        Args:
            text: Input text string.

        Returns:
            A list of chunk strings.
        """
        if not text or not text.strip():
            return []

        words = text.split()
        if len(words) <= self.chunk_size:
            return [text.strip()]

        chunks: List[str] = []
        step = max(self.chunk_size - self.chunk_overlap, 1)
        for start in range(0, len(words), step):
            end = min(start + self.chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end >= len(words):
                break  # last chunk reached

        return chunks

    def chunk_documents(
        self, documents: List[str]
    ) -> Tuple[List[str], List[int]]:
        """Chunk a list of documents and track source indices.

        Args:
            documents: List of document texts.

        Returns:
            A tuple of (chunks, doc_indices) where ``doc_indices[i]``
            is the index of the source document for ``chunks[i]``.
        """
        all_chunks: List[str] = []
        doc_indices: List[int] = []

        for doc_idx, doc in enumerate(documents):
            chunks = self.chunk_text(doc)
            all_chunks.extend(chunks)
            doc_indices.extend([doc_idx] * len(chunks))

        logger.info(
            "Chunked %d documents into %d chunks (size=%d, overlap=%d)",
            len(documents),
            len(all_chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return all_chunks, doc_indices


# ------------------------------------------------------------------
# RAG Pipeline
# ------------------------------------------------------------------

class RAGPipeline:
    """End-to-end RAG pipeline for biomedical question answering.

    Architecture:
        1. **Chunker** -- ``DocumentChunker`` splits documents.
        2. **Encoder** -- ``SentenceTransformer(all-MiniLM-L6-v2)``
           produces dense embeddings.
        3. **Index**   -- FAISS ``IndexFlatIP`` for cosine similarity
           retrieval (embeddings are L2-normalised).
        4. **Generator** -- ``google/flan-t5-base`` synthesises an
           answer conditioned on retrieved context.

    Typical usage::

        rag = RAGPipeline()
        rag.build_index(documents)
        result = rag.query("What is the function of BRCA1?")
    """

    def __init__(
        self,
        embedding_model: Optional[str] = None,
        generator_model: Optional[str] = None,
        chunk_size: int = 256,
        chunk_overlap: int = 64,
        top_k: int = 5,
        max_gen_length: int = 256,
        device: Optional[str] = None,
    ) -> None:
        """Initialise the RAG pipeline components.

        Args:
            embedding_model: SentenceTransformer model name for dense
                             retrieval.
            generator_model: HuggingFace model name for text generation.
            chunk_size: Chunk size in words.
            chunk_overlap: Overlap between chunks in words.
            top_k: Number of chunks to retrieve per query.
            max_gen_length: Maximum generation length in tokens.
            device: ``"cuda"`` or ``"cpu"``.
        """
        self.config = ConfigLoader()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Embedding model
        self.embedding_model_name = (
            embedding_model or self.config.get_model_name("embeddings")
        )

        # Generator model
        self.generator_model_name = (
            generator_model or self.config.get_model_name("generator")
        )

        # Chunking parameters
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.max_gen_length = max_gen_length

        # Chunker instance
        self.chunker = DocumentChunker(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Internal state -- populated by build_index()
        self.chunks: List[str] = []
        self.doc_indices: List[int] = []
        self.index: Any = None  # FAISS index
        self.encoder: Any = None  # SentenceTransformer
        self.generator: Any = None  # T5 model
        self.gen_tokenizer: Any = None  # T5 tokeniser

    # ------------------------------------------------------------------
    # Lazy loading helpers
    # ------------------------------------------------------------------

    def _load_encoder(self) -> None:
        """Lazily load the SentenceTransformer encoder."""
        if self.encoder is not None:
            return
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model: %s", self.embedding_model_name)
        self.encoder = SentenceTransformer(
            self.embedding_model_name, device=self.device
        )

    def _load_generator(self) -> None:
        """Lazily load the Flan-T5 generator and its tokeniser."""
        if self.generator is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        logger.info("Loading generator model: %s", self.generator_model_name)
        self.gen_tokenizer = AutoTokenizer.from_pretrained(
            self.generator_model_name
        )
        self.generator = AutoModelForSeq2SeqLM.from_pretrained(
            self.generator_model_name
        )
        self.generator.to(self.device)

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(
        self,
        documents: List[str],
        batch_size: int = 64,
    ) -> int:
        """Build a FAISS index from a list of documents.

        Documents are chunked, encoded with SentenceTransformer, L2-
        normalised, and stored in a FAISS ``IndexFlatIP`` for inner-
        product (cosine) retrieval.

        Args:
            documents: Raw document texts.
            batch_size: Encoding batch size.

        Returns:
            The number of chunks indexed.
        """
        import faiss

        self._load_encoder()

        # Chunk documents
        self.chunks, self.doc_indices = self.chunker.chunk_documents(documents)

        if not self.chunks:
            logger.warning("No chunks produced -- index is empty.")
            return 0

        # Encode chunks in batches
        logger.info("Encoding %d chunks ...", len(self.chunks))
        embeddings = self.encoder.encode(
            self.chunks,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalise for cosine via IP
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS inner-product index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        logger.info(
            "FAISS index built: %d vectors, dim=%d", self.index.ntotal, dim
        )
        return self.index.ntotal

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve the most relevant chunks for a query.

        Args:
            query: Natural-language query string.
            top_k: Number of results to return (defaults to
                   ``self.top_k``).

        Returns:
            A list of dicts with ``chunk``, ``score``, and ``doc_index``.
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty -- call build_index() first.")
            return []

        self._load_encoder()
        top_k = top_k or self.top_k

        # Encode query
        query_emb = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_emb = np.array(query_emb, dtype=np.float32)

        # Search FAISS index
        scores, indices = self.index.search(query_emb, top_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue  # skip invalid indices
            results.append(
                {
                    "chunk": self.chunks[idx],
                    "score": float(score),
                    "doc_index": int(self.doc_indices[idx]),
                    "chunk_index": int(idx),
                }
            )

        return results

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def generate(
        self,
        query: str,
        context: str,
        max_length: Optional[int] = None,
        num_beams: int = 4,
        temperature: float = 0.7,
    ) -> str:
        """Generate an answer using Flan-T5 conditioned on context.

        Args:
            query: The user's question.
            context: Retrieved context to ground the answer.
            max_length: Maximum generation length in tokens.
            num_beams: Beam search width.
            temperature: Sampling temperature.

        Returns:
            The generated answer string.
        """
        self._load_generator()
        max_length = max_length or self.max_gen_length

        # Build prompt with context and question
        prompt = (
            f"Based on the following biomedical context, answer the question.\n\n"
            f"Context: {context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        # Tokenise and generate
        inputs = self.gen_tokenizer(
            prompt,
            return_tensors="pt",
            max_length=1024,
            truncation=True,
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self.generator.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_length,
                num_beams=num_beams,
                temperature=temperature,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        # Decode output tokens to text
        answer = self.gen_tokenizer.decode(
            outputs[0], skip_special_tokens=True
        )
        return answer.strip()

    # ------------------------------------------------------------------
    # End-to-end query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        max_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Full RAG pipeline: retrieve context then generate an answer.

        Args:
            question: The user's biomedical question.
            top_k: Number of chunks to retrieve.
            max_length: Max generation length.

        Returns:
            A dict with ``question``, ``answer``, ``retrieved_chunks``,
            and ``context``.
        """
        # Step 1: Retrieve relevant chunks
        retrieved = self.retrieve(question, top_k=top_k)

        # Step 2: Build combined context from retrieved chunks
        context_parts = [r["chunk"] for r in retrieved]
        combined_context = " ".join(context_parts)

        # Step 3: Generate answer
        answer = self.generate(
            question, combined_context, max_length=max_length
        )

        return {
            "question": question,
            "answer": answer,
            "context": combined_context,
            "retrieved_chunks": retrieved,
            "num_chunks_retrieved": len(retrieved),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save_index(self, save_dir: str) -> None:
        """Save FAISS index and chunk metadata to disk.

        Args:
            save_dir: Directory path (created if missing).
        """
        import faiss

        os.makedirs(save_dir, exist_ok=True)

        # Save FAISS index
        if self.index is not None:
            index_path = os.path.join(save_dir, "faiss_index.bin")
            faiss.write_index(self.index, index_path)
            logger.info("FAISS index saved to %s", index_path)

        # Save chunk metadata
        meta = {
            "chunks": self.chunks,
            "doc_indices": self.doc_indices,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "embedding_model": self.embedding_model_name,
            "generator_model": self.generator_model_name,
        }
        meta_path = os.path.join(save_dir, "rag_meta.pkl")
        with open(meta_path, "wb") as fh:
            pickle.dump(meta, fh)
        logger.info("RAG metadata saved to %s", meta_path)

    def load_index(self, load_dir: str) -> None:
        """Load FAISS index and chunk metadata from disk.

        Args:
            load_dir: Directory containing saved index files.
        """
        import faiss

        # Load FAISS index
        index_path = os.path.join(load_dir, "faiss_index.bin")
        if os.path.exists(index_path):
            self.index = faiss.read_index(index_path)
            logger.info(
                "FAISS index loaded: %d vectors", self.index.ntotal
            )

        # Load chunk metadata
        meta_path = os.path.join(load_dir, "rag_meta.pkl")
        if os.path.exists(meta_path):
            with open(meta_path, "rb") as fh:
                meta = pickle.load(fh)
            self.chunks = meta.get("chunks", [])
            self.doc_indices = meta.get("doc_indices", [])
            self.chunk_size = meta.get("chunk_size", self.chunk_size)
            self.chunk_overlap = meta.get("chunk_overlap", self.chunk_overlap)
            logger.info("RAG metadata loaded: %d chunks", len(self.chunks))
