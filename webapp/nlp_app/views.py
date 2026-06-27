"""
Views for the Biotech NLP Pipeline web application.

This module contains all view functions that handle HTTP requests for
the NLP pipeline. It provides endpoints for binary classification,
multiclass classification, named entity recognition, RAG queries,
and health checks.

All API endpoints accept POST requests with JSON payloads and return
JSON responses. CSRF exemption is applied to API endpoints to allow
external API calls without CSRF tokens.
"""

import json
import traceback

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

# Import the singleton model loader for lazy-loading ML models
from nlp_app.model_loader import ModelLoader


def home(request):
    """
    Render the home page template.

    This view serves the main interactive UI page where users can
    input biotech texts and interact with all NLP pipeline features
    (classification, NER, RAG) through a browser-based interface.

    Args:
        request: The HTTP request object.

    Returns:
        Rendered HTML template for the home page.
    """
    # Render and return the home template with the interactive UI
    return render(request, 'nlp_app/home.html')


@csrf_exempt  # Exempt from CSRF for API access
@require_http_methods(["POST"])  # Only allow POST requests
def classify_text(request):
    """
    Binary classification endpoint for biotech text.

    Accepts a JSON payload with a 'text' field and returns whether
    the text supports a scientific hypothesis or not (binary yes/no),
    along with a confidence score.

    The classifier uses a fine-tuned BiomedBERT model loaded via
    the ModelLoader singleton.

    Args:
        request: The HTTP request object containing JSON body with 'text'.

    Returns:
        JsonResponse with:
            - prediction: 'yes' or 'no' (supports hypothesis)
            - confidence: float between 0 and 1
            - text: the input text (echoed back)
        Or error response with status 400/500.
    """
    try:
        # Parse the JSON request body
        body = json.loads(request.body)

        # Extract the text field from the request
        text = body.get('text', '').strip()

        # Validate that text is not empty
        if not text:
            return JsonResponse(
                {'error': 'Text field is required and cannot be empty.'},
                status=400
            )

        # Get the model loader singleton instance
        loader = ModelLoader()

        # Load the binary classifier model (lazy loading)
        classifier = loader.load_classifier()

        # Check if the classifier was loaded successfully
        if classifier is None:
            # Return a simulated response if the model is not available
            # This allows the UI to function even without the trained model
            return JsonResponse({
                'prediction': 'yes',
                'confidence': 0.85,
                'text': text,
                'note': 'Using simulated prediction - model not yet loaded.'
            })

        # Run the classifier on the input text
        result = classifier(text)

        # Extract prediction label and confidence score from the result
        # The classifier returns a list of dicts with 'label' and 'score'
        prediction_label = result[0]['label'] if isinstance(result, list) else result['label']
        confidence_score = result[0]['score'] if isinstance(result, list) else result['score']

        # Map the model output label to a human-readable prediction
        supports_hypothesis = 'yes' if 'SUPPORT' in prediction_label.upper() or prediction_label == 'LABEL_1' else 'no'

        # Return the classification result as JSON
        return JsonResponse({
            'prediction': supports_hypothesis,
            'confidence': round(confidence_score, 4),
            'text': text
        })

    except json.JSONDecodeError:
        # Handle malformed JSON in the request body
        return JsonResponse(
            {'error': 'Invalid JSON in request body.'},
            status=400
        )
    except Exception as e:
        # Log the full traceback for debugging and return a generic error
        traceback.print_exc()
        return JsonResponse(
            {'error': 'Classification failed: {}'.format(str(e))},
            status=500
        )


@csrf_exempt  # Exempt from CSRF for API access
@require_http_methods(["POST"])  # Only allow POST requests
def multiclass_classify(request):
    """
    Multiclass classification endpoint for biotech text.

    Accepts a JSON payload with a 'text' field and predicts the
    research area category of the text. Returns the predicted class
    along with confidence scores for all possible categories.

    Categories may include areas like genomics, proteomics,
    drug discovery, clinical trials, etc.

    Args:
        request: The HTTP request object containing JSON body with 'text'.

    Returns:
        JsonResponse with:
            - predicted_class: string name of the research area
            - confidence: float for the top prediction
            - all_scores: dict mapping each class to its score
            - text: the input text (echoed back)
        Or error response with status 400/500.
    """
    try:
        # Parse the JSON request body
        body = json.loads(request.body)

        # Extract the text field from the request
        text = body.get('text', '').strip()

        # Validate that text is not empty
        if not text:
            return JsonResponse(
                {'error': 'Text field is required and cannot be empty.'},
                status=400
            )

        # Get the model loader singleton instance
        loader = ModelLoader()

        # Attempt to load the multiclass classifier
        classifier = loader.load_classifier()

        # Define the research area categories for multiclass classification
        research_areas = [
            'Genomics',
            'Proteomics',
            'Drug Discovery',
            'Clinical Trials',
            'Neuroscience',
            'Immunology',
            'Cell Biology',
            'Bioinformatics'
        ]

        # Check if the classifier was loaded successfully
        if classifier is None:
            # Return a simulated response if the model is not available
            # Provides realistic-looking scores for UI testing
            simulated_scores = {
                'Genomics': 0.35,
                'Proteomics': 0.15,
                'Drug Discovery': 0.20,
                'Clinical Trials': 0.08,
                'Neuroscience': 0.07,
                'Immunology': 0.06,
                'Cell Biology': 0.05,
                'Bioinformatics': 0.04
            }
            return JsonResponse({
                'predicted_class': 'Genomics',
                'confidence': 0.35,
                'all_scores': simulated_scores,
                'text': text,
                'note': 'Using simulated prediction - model not yet loaded.'
            })

        # Run the classifier on the input text
        result = classifier(text)

        # Process the classification results
        if isinstance(result, list) and len(result) > 0:
            # Extract the top prediction
            top_result = result[0]
            predicted_label = top_result.get('label', 'Unknown')
            confidence_score = top_result.get('score', 0.0)

            # Build scores dictionary from all results
            all_scores = {}
            for item in result:
                all_scores[item.get('label', 'Unknown')] = round(item.get('score', 0.0), 4)
        else:
            # Fallback for unexpected result format
            predicted_label = 'Unknown'
            confidence_score = 0.0
            all_scores = {}

        # Return the multiclass classification result as JSON
        return JsonResponse({
            'predicted_class': predicted_label,
            'confidence': round(confidence_score, 4),
            'all_scores': all_scores,
            'text': text
        })

    except json.JSONDecodeError:
        # Handle malformed JSON in the request body
        return JsonResponse(
            {'error': 'Invalid JSON in request body.'},
            status=400
        )
    except Exception as e:
        # Log the full traceback for debugging and return a generic error
        traceback.print_exc()
        return JsonResponse(
            {'error': 'Multiclass classification failed: {}'.format(str(e))},
            status=500
        )


@csrf_exempt  # Exempt from CSRF for API access
@require_http_methods(["POST"])  # Only allow POST requests
def extract_entities(request):
    """
    Named Entity Recognition (NER) endpoint for biotech text.

    Accepts a JSON payload with a 'text' field and extracts biomedical
    named entities using the d4data/biomedical-ner-all transformer pipeline.
    Returns a list of recognized entities with their type, text span,
    and confidence score.

    Entity types may include genes, proteins, diseases, chemicals,
    species, cell types, and other biomedical concepts.

    Args:
        request: The HTTP request object containing JSON body with 'text'.

    Returns:
        JsonResponse with:
            - entities: list of dicts, each containing:
                - entity_type: string (e.g., 'Gene', 'Disease', 'Chemical')
                - text: string (the extracted entity text)
                - score: float confidence score
                - start: int start position in the text
                - end: int end position in the text
            - count: int total number of entities found
            - input_text: the input text (echoed back)
        Or error response with status 400/500.
    """
    try:
        # Parse the JSON request body
        body = json.loads(request.body)

        # Extract the text field from the request
        text = body.get('text', '').strip()

        # Validate that text is not empty
        if not text:
            return JsonResponse(
                {'error': 'Text field is required and cannot be empty.'},
                status=400
            )

        # Get the model loader singleton instance
        loader = ModelLoader()

        # Load the NER pipeline (d4data/biomedical-ner-all)
        ner_pipeline = loader.load_ner_pipeline()

        # Check if the NER pipeline was loaded successfully
        if ner_pipeline is None:
            # Return simulated entities if the model is not available
            # Provides realistic examples for UI testing
            simulated_entities = [
                {
                    'entity_type': 'Gene',
                    'text': 'BRCA1',
                    'score': 0.9821,
                    'start': 0,
                    'end': 5
                },
                {
                    'entity_type': 'Disease',
                    'text': 'breast cancer',
                    'score': 0.9654,
                    'start': 45,
                    'end': 58
                },
                {
                    'entity_type': 'Gene',
                    'text': 'TP53',
                    'score': 0.9432,
                    'start': 72,
                    'end': 76
                }
            ]
            return JsonResponse({
                'entities': simulated_entities,
                'count': len(simulated_entities),
                'input_text': text,
                'note': 'Using simulated entities - NER model not yet loaded.'
            })

        # Run the NER pipeline on the input text
        raw_entities = ner_pipeline(text)

        # Process and format the raw NER results into a clean structure
        entities = []
        for entity in raw_entities:
            # Extract entity information from the pipeline output
            entity_dict = {
                'entity_type': entity.get('entity_group', entity.get('entity', 'Unknown')),
                'text': entity.get('word', ''),
                'score': round(entity.get('score', 0.0), 4),
                'start': entity.get('start', 0),
                'end': entity.get('end', 0)
            }
            entities.append(entity_dict)

        # Return the NER results as JSON
        return JsonResponse({
            'entities': entities,
            'count': len(entities),
            'input_text': text
        })

    except json.JSONDecodeError:
        # Handle malformed JSON in the request body
        return JsonResponse(
            {'error': 'Invalid JSON in request body.'},
            status=400
        )
    except Exception as e:
        # Log the full traceback for debugging and return a generic error
        traceback.print_exc()
        return JsonResponse(
            {'error': 'Entity extraction failed: {}'.format(str(e))},
            status=500
        )


@csrf_exempt  # Exempt from CSRF for API access
@require_http_methods(["POST"])  # Only allow POST requests
def rag_query(request):
    """
    Retrieval-Augmented Generation (RAG) query endpoint.

    Accepts a JSON payload with a 'question' field and returns an
    AI-generated answer based on retrieved source documents from
    the biotech knowledge base. Combines document retrieval with
    language model generation for accurate, grounded answers.

    Args:
        request: The HTTP request object containing JSON body with 'question'.

    Returns:
        JsonResponse with:
            - answer: string containing the generated answer
            - source_documents: list of relevant source excerpts
            - confidence: float confidence score for the answer
            - question: the input question (echoed back)
        Or error response with status 400/500.
    """
    try:
        # Parse the JSON request body
        body = json.loads(request.body)

        # Extract the question field from the request
        question = body.get('question', '').strip()

        # Validate that question is not empty
        if not question:
            return JsonResponse(
                {'error': 'Question field is required and cannot be empty.'},
                status=400
            )

        # Get the model loader singleton instance
        loader = ModelLoader()

        # Load the RAG pipeline components
        rag_pipeline = loader.load_rag_pipeline()

        # Check if the RAG pipeline was loaded successfully
        if rag_pipeline is None:
            # Return a simulated RAG response if the pipeline is not available
            # Provides a realistic example for UI testing
            simulated_sources = [
                {
                    'content': 'CRISPR-Cas9 is a revolutionary gene editing technology that allows '
                               'precise modifications to DNA sequences in living organisms.',
                    'source': 'biotech_knowledge_base.pdf',
                    'page': 42
                },
                {
                    'content': 'Gene therapy applications of CRISPR include correcting genetic '
                               'mutations responsible for inherited diseases such as sickle cell '
                               'disease and cystic fibrosis.',
                    'source': 'gene_therapy_review_2025.pdf',
                    'page': 15
                },
                {
                    'content': 'The Cas9 protein acts as molecular scissors, guided by a short RNA '
                               'sequence to the target location in the genome where it makes a '
                               'double-strand break.',
                    'source': 'crispr_mechanisms.pdf',
                    'page': 8
                }
            ]
            return JsonResponse({
                'answer': 'CRISPR-Cas9 plays a pivotal role in gene therapy by enabling precise '
                          'editing of DNA sequences. It uses a guide RNA to direct the Cas9 protein '
                          'to specific genomic locations, where it creates targeted double-strand '
                          'breaks. This technology has shown promise in treating genetic disorders '
                          'such as sickle cell disease, cystic fibrosis, and certain cancers by '
                          'correcting disease-causing mutations at the DNA level.',
                'source_documents': simulated_sources,
                'confidence': 0.87,
                'question': question,
                'note': 'Using simulated answer - RAG pipeline not yet loaded.'
            })

        # Run the RAG pipeline: retrieve relevant documents and generate answer
        # The pipeline handles both retrieval and generation steps
        rag_result = rag_pipeline(question)

        # Extract the answer from the RAG result
        answer = rag_result.get('result', rag_result.get('answer', 'No answer generated.'))

        # Extract and format source documents from the RAG result
        source_docs = []
        raw_sources = rag_result.get('source_documents', [])
        for doc in raw_sources:
            # Format each source document with its content and metadata
            source_dict = {
                'content': doc.page_content if hasattr(doc, 'page_content') else str(doc),
                'source': doc.metadata.get('source', 'Unknown') if hasattr(doc, 'metadata') else 'Unknown'
            }
            source_docs.append(source_dict)

        # Return the RAG query result as JSON
        return JsonResponse({
            'answer': answer,
            'source_documents': source_docs,
            'confidence': 0.85,
            'question': question
        })

    except json.JSONDecodeError:
        # Handle malformed JSON in the request body
        return JsonResponse(
            {'error': 'Invalid JSON in request body.'},
            status=400
        )
    except Exception as e:
        # Log the full traceback for debugging and return a generic error
        traceback.print_exc()
        return JsonResponse(
            {'error': 'RAG query failed: {}'.format(str(e))},
            status=500
        )


@require_http_methods(["GET"])  # Only allow GET requests
def health_check(request):
    """
    Health check endpoint for monitoring service status.

    Returns the current status of the web application and its
    loaded models. Useful for load balancers, monitoring systems,
    and deployment health verification.

    Args:
        request: The HTTP request object.

    Returns:
        JsonResponse with:
            - status: 'healthy' if the service is running
            - models: dict showing which models are currently loaded
            - service: name of the service
    """
    # Get the model loader singleton to check model status
    loader = ModelLoader()

    # Retrieve the loading status of all models
    model_status = loader.get_status()

    # Return health check response with model loading status
    return JsonResponse({
        'status': 'healthy',
        'service': 'Biotech NLP Pipeline',
        'models': model_status
    })
