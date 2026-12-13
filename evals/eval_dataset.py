"""Minimal golden dataset for smoke-testing the RAGAS eval pipeline."""

from evals.ragas_evals import EvalSample

GOLDEN_SAMPLES: list[EvalSample] = [
    EvalSample(
        question="What is retrieval-augmented generation?",
        answer=(
            "Retrieval-augmented generation (RAG) is a technique that combines "
            "a retrieval system with a language model. The retriever fetches relevant "
            "documents from a knowledge base, and the LLM generates an answer grounded "
            "in those documents."
        ),
        contexts=[
            "RAG stands for Retrieval-Augmented Generation. It grounds LLM responses "
            "in external knowledge by first retrieving relevant documents.",
            "The retrieval step uses vector similarity search or BM25 to find documents "
            "that match the user query before generation.",
        ],
        ground_truth=(
            "RAG is a method that enhances LLM responses by retrieving relevant "
            "documents from an external knowledge base before generating an answer."
        ),
    ),
    EvalSample(
        question="What is hybrid search in RAG?",
        answer=(
            "Hybrid search combines dense vector search (embeddings) with sparse "
            "keyword search (BM25) to improve retrieval recall. The results are "
            "typically merged using Reciprocal Rank Fusion."
        ),
        contexts=[
            "Hybrid search in RAG merges dense (embedding-based) and sparse (BM25) "
            "retrieval results to leverage both semantic and keyword matching.",
            "Reciprocal Rank Fusion (RRF) is a common method for combining ranked "
            "lists from different retrieval strategies.",
        ],
        ground_truth=(
            "Hybrid search combines vector similarity search with BM25 keyword search, "
            "merging results to improve retrieval quality."
        ),
    ),
]
