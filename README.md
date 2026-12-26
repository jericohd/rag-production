# RAG en producción · RAG in production

Respuestas sobre tus documentos, con lo que separa una demo de un sistema que se puede dar a usuarios:
cada empresa ve sólo lo suyo, los datos personales se tachan antes de guardar, lo que no tiene respaldo
no se entrega, y una evaluación decide si se publica.

Answers over your documents, with what separates a demo from a system real users can have: tenant
isolation, PII redaction before storage, unsupported answers withheld, and an eval that gates releases.

## El antes y el después

Auditamos este mismo repositorio el 19-dic-2026 (versión `e69193b`): 207 pruebas pasaban y el sistema
armado no contestaba ninguna pregunta. Salieron 14 hallazgos, 6 de ellos bloqueaban la salida. Al
corregirlos apareció otro que la auditoría no vio: el verificador leía «neutral» como «respaldada», y sólo
entendía inglés. Después, dos revisiones independientes encontraron más fallos en la propia corrección. Las pruebas que
lo vigilan están en [`tests/test_auditoria.py`](tests/test_auditoria.py) y [`tests/test_e2e.py`](tests/test_e2e.py).

## Qué hace · What it does

| Paso | Cómo |
|---|---|
| Quién entra | Llave por persona en `X-API-Key`. La empresa sale de la llave, nunca de la petición. Permiso aparte para subir y borrar |
| Subir | Tacha correo, teléfono, CURP, RFC, CLABE, tarjeta e IP; reemplaza por `doc_id` en una transacción: o queda la nueva o sigue la anterior |
| Buscar | Por significado (pgvector) y por palabra (BM25), y un reranker decide qué es relevante |
| Contestar | Toda cifra debe estar en los documentos y un verificador multilingüe revisa que la respuesta tenga respaldo y conteste esa pregunta. Sin respaldo, `/v1/query` dice que no sabe |
| Cuidar | Límite por persona, tamaño máximo, errores con folio, costo con el consumo que reporta el proveedor |
| Vigilar | `/health` revisa base, buscador, verificador y modelo; trazas en Langfuse (opcional, para peticiones con `trace_id`) |
| Ahorrar | Caché de preguntas repetidas en Redis (opcional), separada por empresa; se renueva cuando cambia un documento |

## Correr · Run

**Con Docker**, todo incluido (unos 3 GB de memoria; la primera vez tarda por los modelos):

```bash
cp .env.example .env            # llena API_KEYS, OPENAI_API_KEY y POSTGRES_PASSWORD
docker compose up -d --wait     # termina cuando /health contesta «ok»
```

Respaldar y restaurar (el respaldo lleva los documentos completos: guárdalo como tal):

```bash
docker compose exec -T db pg_dump -U rag -Fc rag > respaldo.dump
docker compose stop api redis   # redis se vacía al apagarse: así no quedan respuestas de antes
docker compose exec -T db pg_restore -U rag -d rag --clean --if-exists --single-transaction < respaldo.dump
docker compose up -d --wait
```

Queda sólo en `127.0.0.1:8000`; para publicarlo, pon delante un proxy con HTTPS.

**Sin Docker** necesitas Python 3.11, Postgres con [pgvector](https://github.com/pgvector/pgvector) y una llave de OpenAI.
La primera vez baja unos 700 MB de modelos abiertos (reranker y verificador).

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # llena API_KEYS, OPENAI_API_KEY y POSTGRES_URL
uvicorn api.main:app
```

```bash
curl localhost:8000/health
curl localhost:8000/v1/ingest -H "X-API-Key: $LLAVE" -H 'Content-Type: application/json' \
  -d '{"doc_id": "garantias", "content": "La garantía de la bomba dura 24 meses."}'
curl localhost:8000/v1/query -H "X-API-Key: $LLAVE" -H 'Content-Type: application/json' \
  -d '{"query": "¿Cuánto dura la garantía de la bomba?"}'
curl -X DELETE localhost:8000/v1/documents/garantias -H "X-API-Key: $LLAVE"
```

`/v1/query/stream` responde en vivo (SSE). El texto sale antes de verificarse: si al final llega
`answer_ok: false`, tu pantalla debe retirarlo. El formato está en [`api/routes/query_stream.py`](api/routes/query_stream.py).

## Pruebas y evaluación · Tests and eval

```bash
pytest -q                                      # sin servicios ni llaves (la primera vez baja el vocabulario de tiktoken)
TEST_POSTGRES_URL=postgresql+psycopg://... TEST_REDIS_URL=redis://... pytest -q   # además, el sistema armado
RAG_KEY=$LLAVE python -m evals.run_eval        # 32 preguntas al sistema encendido; falla debajo del mínimo
```

Medido el 25-dic-2026 en macOS con Postgres 16: 32 preguntas en español sobre una empresa ficticia, 8 de
ellas sin respuesta posible. Embeddings `all-MiniLM-L6-v2` y respuestas de Claude Haiku. Tres corridas
([resultados completos](evals/resultados/)):

| | Mínimo | Resultado de cada corrida |
|---|---|---|
| Encuentra el documento correcto | 90% | 100% · 100% · 100% |
| Contesta con el dato correcto | 80% | 87.5% · 87.5% · 87.5% |
| Admite que no sabe | 85% | 100% · 100% · 100% |

Lo que falló fueron silencios: contestó que no sabía. No entregó ningún dato falso en estas
corridas. Parte de estas preguntas sirvió para afinarlo, así que con las tuyas mídelo de nuevo.

## Lo que todavía no hace · Limits

- La evaluación no se ha corrido con los modelos de OpenAI que trae por omisión: hazlo antes de publicar, con tus preguntas.
- El filtro de datos personales usa patrones: no reconoce nombres ni direcciones, y tacha cualquier número de 10 dígitos seguidos.
- El filtro de ataques es una primera barrera. La defensa es quién puede subir documentos y separar datos de instrucciones.
- El verificador es un modelo chico y se equivoca en los dos sentidos. Con 76 casos difíciles
  ([`evals/calibracion.json`](evals/calibracion.json)) entrega 5 de 28 respuestas falsas y retiene 10 de 48 correctas. Mídelo con
  tus casos: `python -m evals.calibrar`. Para salud, dinero o temas legales, que una persona revise.
- No incluye HTTPS, respaldos programados ni prueba de penetración.

Licencia [MIT](LICENSE). Hecho por Jerico Hernández · Jerico Labs.
