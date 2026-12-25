# RAG Production Demo — agentstoproduction.com
## Contexto
Demo production-ready para CTOs/founders. Diferenciador: prototipo vs producción real.
Autor: Jerico Hernandez — AI Production Specialist

## Stack
Python 3.11 · LangChain · pgvector · FastAPI · RAGAS · Langfuse · pytest

## Criterios de producción (NO negociables)
- TDD: test failing ANTES de código (Superpowers lo fuerza — no negociar)
- Hybrid search: dense embeddings + BM25 sparse, no solo vectores
- Reranking: cross-encoder sobre top-k antes de enviar al LLM
- Evals: `evals/run_eval.py` pregunta al sistema encendido y falla debajo de MINIMOS; RAGAS con `--ragas`
- Toda ruta /v1 exige llave (lo vigila tests/test_auditoria.py) y todo texto de usuario pasa por scrub()
- Observabilidad: cada query registra latencia, tokens y puntaje; a Langfuse sólo si la petición trae `trace_id`
- Fallback: comportamiento explícito cuando retriever retorna 0 resultados
- Config centralizada: todo via config.py + env vars, cero hardcoding

## Estructura de carpetas esperada
rag-production/
├── ingestion/      # chunking, loaders, embedding pipeline
├── retrieval/      # retriever, hybrid search, reranker
├── evals/          # RAGAS metrics, eval datasets
├── observability/  # Langfuse integration, logging
├── api/            # FastAPI endpoints
├── tests/          # pytest, incluyendo casos de fallo
└── config.py       # config centralizada

## Para Agent Teams / subagentes
- Revisa TaskList antes de empezar cualquier tarea
- No toques evals/ sin correr /rag-production-check primero
- Cada commit debe ser atómico y descriptivo
- Usa isolation: worktree para trabajo paralelo
