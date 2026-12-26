FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
# torch para CPU primero: la versión por omisión en Linux trae varios GB de CUDA que aquí no se usan
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)" \
 && pip install --no-cache-dir -r requirements.txt
COPY config.py db.py ./
COPY api api
COPY cache cache
COPY evals evals
COPY ingestion ingestion
COPY observability observability
COPY retrieval retrieval
RUN useradd --create-home app && mkdir /modelos && chown app /modelos
USER app
ENV HF_HOME=/modelos TIKTOKEN_CACHE_DIR=/modelos/tiktoken PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
