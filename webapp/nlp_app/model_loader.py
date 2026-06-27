"""
Model Loader module for the Biotech NLP Pipeline.

This module implements a thread-safe singleton ModelLoader class that
manages the lazy loading of all ML/NLP models used by the pipeline.
Models are loaded only when first requested and cached for subsequent
use, preventing redundant loading and reducing memory usage.

Supported models:
    - NER Pipeline: d4data/biomedical-ner-all (token classification)
    - Binary Classifier: Fine-tuned BiomedBERT for hypothesis support
    - RAG Pipeline: Retrieval-augmented generation components

Thread safety is ensured via threading locks to prevent race conditions
when multiple requests trigger model loading simultaneously.
"""

import threading
import traceback


class ModelLoader:
    """
    Singleton class for managing NLP model loading.

    Uses the singleton pattern to ensure only one instance exists
    across the entire application, preventing duplicate model loading.
    All model loading is lazy (on first access) and thread-safe.

    Attributes:
        _instance: Class-level reference to the singleton instance.
        _lock: Class-level lock for thread-safe singleton creation.
        _ner_pipeline: Cached NER pipeline instance.
        _classifier: Cached classifier pipeline instance.
        _rag_pipeline: Cached RAG pipeline instance.
        _ner_lock: Lock for thread-safe NER pipeline loading.
        _classifier_lock: Lock for thread-safe classifier loading.
        _rag_lock: Lock for thread-safe RAG pipeline loading.
    """

    # Class-level singleton instance reference
    _instance = None

    # Class-level lock for thread-safe singleton creation
    _lock = threading.Lock()

    def __new__(cls):
        """
        Create or return the singleton instance.

        Uses double-checked locking to ensure thread safety while
        minimizing lock contention after the instance is created.

        Returns:
            The singleton ModelLoader instance.
        """
        # First check without lock (fast path for already-created instance)
        if cls._instance is None:
            # Acquire lock for thread-safe instance creation
            with cls._lock:
                # Second check with lock (prevents race condition)
                if cls._instance is None:
                    # Create the singleton instance
                    instance = super().__new__(cls)

                    # Initialize model placeholders to None (not yet loaded)
                    instance._ner_pipeline = None
                    instance._classifier = None
                    instance._rag_pipeline = None

                    # Create individual locks for each model loading operation
                    # This allows different models to load concurrently
                    instance._ner_lock = threading.Lock()
                    instance._classifier_lock = threading.Lock()
                    instance._rag_lock = threading.Lock()

                    # Store the singleton instance
                    cls._instance = instance

        # Return the singleton instance
        return cls._instance

    def load_ner_pipeline(self):
        """
        Load the biomedical NER pipeline using d4data/biomedical-ner-all.

        Uses the Hugging Face transformers library to load a pre-trained
        token classification pipeline specialized for biomedical named
        entity recognition. The pipeline can identify genes, proteins,
        diseases, chemicals, species, and other biomedical entities.

        The model is loaded lazily on first call and cached for
        subsequent requests. Loading is thread-safe via a dedicated lock.

        Returns:
            The loaded NER pipeline object, or None if loading fails.
        """
        # Return cached pipeline if already loaded (fast path)
        if self._ner_pipeline is not None:
            return self._ner_pipeline

        # Acquire lock for thread-safe loading
        with self._ner_lock:
            # Double-check after acquiring lock (another thread may have loaded it)
            if self._ner_pipeline is not None:
                return self._ner_pipeline

            try:
                # Import the transformers pipeline function
                from transformers import pipeline

                # Print loading status (ASCII only for Windows cp1252 compatibility)
                print("[ModelLoader] Loading NER pipeline: d4data/biomedical-ner-all ...")

                # Load the biomedical NER pipeline with aggregation strategy
                # 'simple' aggregation merges sub-word tokens into complete entities
                self._ner_pipeline = pipeline(
                    "token-classification",
                    model="d4data/biomedical-ner-all",
                    aggregation_strategy="simple"
                )

                # Print success message
                print("[ModelLoader] NER pipeline loaded successfully.")

            except ImportError:
                # Handle case where transformers library is not installed
                print("[ModelLoader] ERROR: transformers library not installed.")
                print("[ModelLoader] Install with: pip install transformers torch")
                self._ner_pipeline = None

            except Exception as e:
                # Handle any other errors during model loading
                print("[ModelLoader] ERROR: Failed to load NER pipeline: {}".format(str(e)))
                traceback.print_exc()
                self._ner_pipeline = None

        # Return the loaded pipeline (or None if loading failed)
        return self._ner_pipeline

    def load_classifier(self):
        """
        Load the BiomedBERT binary classifier for hypothesis support detection.

        Attempts to load a fine-tuned BiomedBERT model for classifying
        biotech texts as supporting or not supporting a scientific hypothesis.
        The model is expected to be saved in the project's models directory.

        Falls back gracefully if the model files are not found, allowing
        the application to run with simulated predictions.

        The model is loaded lazily on first call and cached for
        subsequent requests. Loading is thread-safe via a dedicated lock.

        Returns:
            The loaded classifier pipeline object, or None if loading fails.
        """
        # Return cached classifier if already loaded (fast path)
        if self._classifier is not None:
            return self._classifier

        # Acquire lock for thread-safe loading
        with self._classifier_lock:
            # Double-check after acquiring lock
            if self._classifier is not None:
                return self._classifier

            try:
                # Import the transformers pipeline function
                from transformers import pipeline
                import os

                # Print loading status (ASCII only)
                print("[ModelLoader] Loading BiomedBERT classifier ...")

                # Define possible model paths to search for the trained model
                # Check multiple locations where the model might be saved
                possible_paths = [
                    os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'binary_classifier'),
                    os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'biomedbert_classifier'),
                    os.path.join(os.path.dirname(__file__), '..', '..', 'outputs', 'binary_classifier'),
                ]

                # Search for the model in each possible path
                model_path = None
                for path in possible_paths:
                    # Normalize the path and check if it exists
                    normalized_path = os.path.normpath(path)
                    if os.path.exists(normalized_path):
                        model_path = normalized_path
                        print("[ModelLoader] Found model at: {}".format(model_path))
                        break

                # Load the model if a valid path was found
                if model_path is not None:
                    # Load the text classification pipeline with the local model
                    self._classifier = pipeline(
                        "text-classification",
                        model=model_path,
                        tokenizer=model_path
                    )
                    print("[ModelLoader] Classifier loaded successfully.")
                else:
                    # Model files not found - application will use simulated predictions
                    print("[ModelLoader] WARNING: Classifier model not found in expected paths.")
                    print("[ModelLoader] The application will use simulated predictions.")
                    print("[ModelLoader] Train the model first or place it in the models/ directory.")
                    self._classifier = None

            except ImportError:
                # Handle case where transformers library is not installed
                print("[ModelLoader] ERROR: transformers library not installed.")
                print("[ModelLoader] Install with: pip install transformers torch")
                self._classifier = None

            except Exception as e:
                # Handle any other errors during model loading
                print("[ModelLoader] ERROR: Failed to load classifier: {}".format(str(e)))
                traceback.print_exc()
                self._classifier = None

        # Return the loaded classifier (or None if loading failed)
        return self._classifier

    def load_rag_pipeline(self):
        """
        Load the RAG (Retrieval-Augmented Generation) pipeline components.

        Sets up the complete RAG pipeline which consists of:
        1. A document store / vector database for knowledge retrieval
        2. An embedding model for document and query vectorization
        3. A language model for answer generation

        The RAG pipeline combines document retrieval with language model
        generation to provide grounded, accurate answers to biotech questions.

        The pipeline is loaded lazily on first call and cached for
        subsequent requests. Loading is thread-safe via a dedicated lock.

        Returns:
            The loaded RAG pipeline object, or None if loading fails.
        """
        # Return cached RAG pipeline if already loaded (fast path)
        if self._rag_pipeline is not None:
            return self._rag_pipeline

        # Acquire lock for thread-safe loading
        with self._rag_lock:
            # Double-check after acquiring lock
            if self._rag_pipeline is not None:
                return self._rag_pipeline

            try:
                # Print loading status (ASCII only)
                print("[ModelLoader] Loading RAG pipeline components ...")

                # Attempt to import LangChain components for RAG
                import os

                # Define the path to the vector store (FAISS index)
                vector_store_path = os.path.normpath(
                    os.path.join(os.path.dirname(__file__), '..', '..', 'vector_store')
                )

                # Check if the vector store exists
                if os.path.exists(vector_store_path):
                    # Import LangChain components for building the RAG chain
                    from langchain_community.vectorstores import FAISS
                    from langchain_community.embeddings import HuggingFaceEmbeddings
                    from langchain.chains import RetrievalQA
                    from langchain_community.llms import HuggingFacePipeline

                    # Load the embedding model for document vectorization
                    print("[ModelLoader] Loading embedding model ...")
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2"
                    )

                    # Load the FAISS vector store from disk
                    print("[ModelLoader] Loading FAISS vector store ...")
                    vectorstore = FAISS.load_local(
                        vector_store_path,
                        embeddings,
                        allow_dangerous_deserialization=True
                    )

                    # Create a retriever from the vector store
                    # k=3 means retrieve the top 3 most relevant documents
                    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

                    # Load the language model for answer generation
                    print("[ModelLoader] Loading language model for generation ...")
                    from transformers import pipeline as hf_pipeline

                    # Use a text generation model for answer synthesis
                    generator = hf_pipeline(
                        "text2text-generation",
                        model="google/flan-t5-base",
                        max_length=512
                    )

                    # Wrap the HuggingFace pipeline for LangChain compatibility
                    llm = HuggingFacePipeline(pipeline=generator)

                    # Build the RetrievalQA chain combining retriever and LLM
                    self._rag_pipeline = RetrievalQA.from_chain_type(
                        llm=llm,
                        chain_type="stuff",
                        retriever=retriever,
                        return_source_documents=True
                    )

                    print("[ModelLoader] RAG pipeline loaded successfully.")
                else:
                    # Vector store not found - application will use simulated responses
                    print("[ModelLoader] WARNING: Vector store not found at: {}".format(
                        vector_store_path
                    ))
                    print("[ModelLoader] The application will use simulated RAG responses.")
                    print("[ModelLoader] Build the vector store first using the data pipeline.")
                    self._rag_pipeline = None

            except ImportError as e:
                # Handle missing dependencies for RAG pipeline
                print("[ModelLoader] ERROR: Missing dependencies for RAG pipeline: {}".format(
                    str(e)
                ))
                print("[ModelLoader] Install with: pip install langchain langchain-community faiss-cpu")
                self._rag_pipeline = None

            except Exception as e:
                # Handle any other errors during RAG pipeline loading
                print("[ModelLoader] ERROR: Failed to load RAG pipeline: {}".format(str(e)))
                traceback.print_exc()
                self._rag_pipeline = None

        # Return the loaded RAG pipeline (or None if loading failed)
        return self._rag_pipeline

    def get_status(self):
        """
        Get the current loading status of all models.

        Returns a dictionary indicating which models are currently loaded
        and available for inference. Useful for health checks and monitoring.

        Returns:
            dict: A dictionary with model names as keys and boolean
                  loaded status as values. Example:
                  {
                      'ner_pipeline': True,
                      'classifier': False,
                      'rag_pipeline': False
                  }
        """
        # Build and return the status dictionary for all models
        return {
            'ner_pipeline': self._ner_pipeline is not None,
            'classifier': self._classifier is not None,
            'rag_pipeline': self._rag_pipeline is not None
        }
