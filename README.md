# RAG en producción · RAG in production

Un RAG con lo que separa un prototipo de un sistema en producción: búsqueda híbrida,
reranking, evals automáticas, detección de alucinaciones, caché semántico, filtro de PII
y observabilidad de costo y latencia.

A RAG with what separates a prototype from a production system: hybrid search,
reranking, automated evals, hallucination detection, semantic cache, PII filtering and
cost/latency observability.

## Qué incluye · What's inside

| Carpeta | Qué hace |
|---|---|
| `ingestion/` | Chunking (incluye parent-child), embeddings, filtro de PII antes de indexar |
| `retrieval/` | Dense + BM25 híbrido, HyDE, multi-query, reranker cross-encoder |
| `evals/` | RAGAS (faithfulness, answer relevancy, context recall), detector de alucinaciones NLI, evaluación en línea |
| `cache/` | Caché semántico en Redis con umbral de similitud |
| `observability/` | Trazas en Langfuse, costo por consulta, logs estructurados |
| `api/` | FastAPI con streaming, rate limiting y middleware de seguridad |
| `tests/` | pytest de cada componente, incluidos los casos de falla |

## Correr · Run

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
OPENAI_API_KEY=test POSTGRES_URL=postgresql+psycopg://u:p@localhost/test pytest -q   # valores de prueba, sin llaves reales
cp .env.example .env           # para correr la API: OpenAI, Postgres+pgvector, Redis, Langfuse
uvicorn api.main:app --reload
```

## Pruebas · Tests

Instalación limpia con `requirements.txt` y Python 3.11 (12-dic-2026):

```
$ OPENAI_API_KEY=test POSTGRES_URL=postgresql+psycopg://u:p@localhost/test pytest -q
207 passed
```

Hecho por Jerico Hernández · Jerico Labs.
