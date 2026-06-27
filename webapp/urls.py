"""
URL configuration for the Biotech NLP Pipeline webapp.

This module defines all URL routes for the application, mapping URL paths
to their corresponding view functions. It includes the home page and all
API endpoints for NLP tasks.

URL Patterns:
    /                  - Home page with interactive UI
    /api/classify/     - Binary classification endpoint (POST)
    /api/multiclass/   - Multiclass classification endpoint (POST)
    /api/ner/          - Named Entity Recognition endpoint (POST)
    /api/rag/          - Retrieval-Augmented Generation query endpoint (POST)
    /api/health/       - Health check endpoint (GET)
"""

from django.contrib import admin
from django.urls import path

# Import all view functions from the nlp_app
from nlp_app import views

urlpatterns = [
    # Django admin interface
    path('admin/', admin.site.urls),

    # Home page - renders the main interactive UI
    path('', views.home, name='home'),

    # API endpoint for binary classification (hypothesis support detection)
    path('api/classify/', views.classify_text, name='classify_text'),

    # API endpoint for multiclass classification (research area prediction)
    path('api/multiclass/', views.multiclass_classify, name='multiclass_classify'),

    # API endpoint for Named Entity Recognition (biomedical entity extraction)
    path('api/ner/', views.extract_entities, name='extract_entities'),

    # API endpoint for RAG-based question answering
    path('api/rag/', views.rag_query, name='rag_query'),

    # Health check endpoint for monitoring service status
    path('api/health/', views.health_check, name='health_check'),
]
