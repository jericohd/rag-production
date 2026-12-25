"""El sistema armado: Postgres con pgvector, reranker y verificador reales; sólo OpenAI es falso.

    TEST_POSTGRES_URL=postgresql+psycopg://... [TEST_REDIS_URL=redis://...] pytest tests/test_e2e.py
"""
import json
import os
import threading
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from tests.conftest import LLAVE, LLAVE_LECTURA, LLAVE_OTRA

pytestmark = pytest.mark.skipif("TEST_POSTGRES_URL" not in os.environ, reason="necesita TEST_POSTGRES_URL")


@pytest.fixture(scope="module")
def app():
    from tests.openai_falso import servir
    s = servir()
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{s.server_port}/v1"
    from api import deps
    from api.main import app
    from api.routes import query, query_stream
    from config import settings
    settings.redis_url = os.environ.get("TEST_REDIS_URL", "")
    for pieza in (deps.get_pipeline, deps.get_store, deps.get_retriever, deps.get_cache, query._get_llm, query_stream._get_llm):
        pieza.cache_clear()  # otras pruebas pudieron crearlas apuntando a otro lado
    deps._salud = None
    with TestClient(app):  # corre el arranque real
        yield app
    s.shutdown()
    settings.redis_url = ""
    deps.get_cache.cache_clear()


@pytest.fixture(autouse=True)
def base_limpia(app):
    from db import get_engine
    with get_engine().begin() as c:
        c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                       "(SELECT uuid FROM langchain_pg_collection WHERE name = 'pruebas')"))
        c.execute(text("UPDATE rag_cambios SET n = n + 1 WHERE col = 'pruebas'"))


@pytest.fixture
def ana(app):
    return TestClient(app, headers=LLAVE)


def subir(c, texto, doc_id=None):
    r = c.post("/v1/ingest", json={"content": texto, "doc_id": doc_id})
    assert r.status_code == 200, r.text
    return r.json()


def preguntar(c, q, **k):
    r = c.post("/v1/query", json={"query": q, **k})
    assert r.status_code == 200, r.text
    return r.json()


MANUAL = "The warranty of the pump lasts 24 months."


def test_arranca_sano_y_contesta(ana):
    assert ana.get("/health").json() == {
        "status": "ok", "checks": {"database": True, "retriever": True, "verifier": True, "model": True}}
    subir(ana, MANUAL, "manual")
    r = preguntar(ana, "How long does the warranty of the pump last?")
    assert "24 months" in r["answer"] and not r["fallback"] and r["cost_usd"] > 0
    assert r["sources"][0]["metadata"]["doc_id"] == "manual"


def test_en_vivo(ana):
    subir(ana, MANUAL, "manual")
    t = ana.post("/v1/query/stream", json={"query": "How long does the warranty of the pump last?"}).text
    ev = [json.loads(x.removeprefix("data: ")) for x in t.split("\n\n") if x]
    assert "24 months" in "".join(e.get("token", "") for e in ev)
    assert ev[-1]["done"] and ev[-1]["answer_ok"] and ev[-1]["cost_usd"] > 0


def test_una_empresa_no_ve_lo_de_otra(app, ana):
    subir(ana, MANUAL, "manual")
    q = "How long does the warranty of the pump last?"
    assert not preguntar(TestClient(app, headers=LLAVE_LECTURA), q)["fallback"]
    otra = TestClient(app, headers=LLAVE_OTRA)
    assert preguntar(otra, q)["fallback"] and preguntar(otra, q)["sources"] == []
    assert otra.delete("/v1/documents/manual").status_code == 404
    subir(otra, "The warranty of the pump lasts 3 months.", "manual")  # mismo doc_id, otra empresa
    assert "24 months" in preguntar(ana, q)["answer"]
    assert "3 months" in preguntar(otra, q)["answer"]


def test_reemplazar_y_borrar_se_notan_de_inmediato(ana):
    q = "How long does the warranty of the pump last?"
    subir(ana, MANUAL, "manual")
    assert "24 months" in preguntar(ana, q)["answer"]
    subir(ana, "The warranty of the pump lasts 36 months.", "manual")
    r = preguntar(ana, q)
    assert "36 months" in r["answer"] and len(r["sources"]) == 1
    assert ana.delete("/v1/documents/manual").json()["chunks_deleted"] == 1
    assert preguntar(ana, q)["fallback"]


def test_subir_dos_veces_no_duplica(ana):
    assert subir(ana, MANUAL)["doc_id"] == subir(ana, MANUAL)["doc_id"]
    assert len(preguntar(ana, "How long does the warranty of the pump last?")["sources"]) == 1


@pytest.mark.parametrize("falla", ["proveedor", "base"])
def test_si_algo_falla_el_documento_viejo_sigue(ana, falla):
    from ingestion import document_store as ds
    subir(ana, MANUAL, "manual")
    if falla == "proveedor":
        roto = patch("langchain_openai.OpenAIEmbeddings.embed_documents", side_effect=RuntimeError)
    else:  # truena después de borrar la versión vieja, dentro de la transacción
        roto = patch.object(ds, "_COL", "(SELECT 1/0)")
    with roto:
        assert ana.post("/v1/ingest", json={"content": "nuevo", "doc_id": "manual"}).status_code == 502
    r = preguntar(ana, "How long does the warranty of the pump last?")
    assert "24 months" in r["answer"] and len(r["sources"]) == 1


def test_busqueda_por_palabra_separa_empresas(ana, app):
    from api.deps import get_retriever
    otra = TestClient(app, headers=LLAVE_OTRA)
    for i in range(5):  # con un solo documento BM25 no devuelve nada y la prueba no probaría nada
        subir(ana, f"acme zebra{i} manual number {i}", f"a{i}")
        subir(otra, f"otra zebra{i} manual number {i}", f"o{i}")
    bm25 = get_retriever().hybrid.sparse
    for empresa in ("acme", "otra"):
        d = bm25.retrieve("zebra3", empresa)
        assert [x.metadata["tenant"] for x in d] == [empresa]


def test_lo_visto_antes_de_borrar_no_revive(ana):
    """Entre leer el marcador y buscar entra un documento, y luego se borra: nadie debe volver a verlo."""
    from api.deps import get_retriever, get_store
    subir(ana, "Unrelated text about bicycles.", "otro")
    real, intercalado = get_store().marker, []

    def marcador(tenant):
        n = real(tenant)
        if not intercalado:
            intercalado.append(1)
            subir(ana, MANUAL, "manual")
        return n
    q = "How long does the warranty of the pump last?"
    with patch.object(get_store(), "marker", marcador):
        assert "24 months" in preguntar(ana, q)["answer"]
    antes = get_store().marker("acme")
    ana.delete("/v1/documents/manual")
    assert get_store().marker("acme") > antes
    assert preguntar(ana, q)["fallback"]
    assert all("24 months" not in d.page_content for d in get_retriever().hybrid.sparse.retrieve("warranty pump months", "acme"))


def test_subidas_a_la_vez_dejan_una_sola_version(app, ana):
    hilos = [threading.Thread(target=subir, args=(ana, f"The warranty of the pump lasts {n} months.", "manual"))
             for n in range(10, 18)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert len(preguntar(ana, "How long does the warranty of the pump last?")["sources"]) == 1


def test_borrar_durante_un_reemplazo_espera_y_borra(ana):
    from db import get_engine
    from ingestion.document_store import DocumentStore
    subir(ana, MANUAL, "manual")
    codigos = []
    borra = threading.Thread(target=lambda: codigos.append(ana.delete("/v1/documents/manual").status_code))
    with get_engine().begin() as c:  # un reemplazo a medias: ya quitó la versión vieja y aún no termina
        DocumentStore._formarse(c, "acme", "manual")
        fila = c.execute(text("DELETE FROM langchain_pg_embedding WHERE cmetadata->>'doc_id' = 'manual' "
                              "RETURNING collection_id, embedding::text, document, cmetadata::text")).one()
        borra.start()
        borra.join(0.5)
        c.execute(text("INSERT INTO langchain_pg_embedding (id, collection_id, embedding, document, cmetadata) "
                       "VALUES ('nuevo', :a, CAST(:b AS vector), :c, CAST(:d AS jsonb))"), dict(zip("abcd", fila)))
    borra.join()
    assert codigos == [200] and preguntar(ana, "How long does the warranty of the pump last?")["fallback"]


@pytest.mark.parametrize("falsa", ["24 meses.", "El sello mecánico tiene garantía de 24 meses.", "Tiene garantía de 7 meses."])
def test_respuesta_falsa_con_verificador_real_no_se_entrega(ana, falsa):
    from evals.dataset import DOCUMENTOS
    subir(ana, DOCUMENTOS["garantias"], "garantias")
    with patch("tests.openai_falso.Falso.contestar", staticmethod(lambda *a: falsa)):
        assert preguntar(ana, "¿Qué garantía tiene el sello mecánico?")["fallback"]
    with patch("tests.openai_falso.Falso.contestar", staticmethod(lambda *a: "El sello mecánico tiene garantía de 6 meses.")):
        assert "6 meses" in preguntar(ana, "¿Qué garantía tiene el sello mecánico?")["answer"]


def test_preguntas_a_la_vez(ana):
    subir(ana, MANUAL, "manual")
    malas = []

    def uno():
        r = ana.post("/v1/query", json={"query": "How long does the warranty of the pump last?"})
        if r.status_code != 200 or "24 months" not in r.json()["answer"]:
            malas.append(r.text)
    hilos = [threading.Thread(target=uno) for _ in range(20)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert malas == []


@pytest.mark.skipif("TEST_REDIS_URL" not in os.environ, reason="necesita TEST_REDIS_URL")
def test_cache_acierta_y_se_renueva(app, ana):
    q = "How long does the warranty of the pump last?"
    subir(ana, MANUAL, "manual")
    assert preguntar(ana, q)["cached"] is False
    segunda = preguntar(ana, q)
    assert segunda["cached"] is True and "24 months" in segunda["answer"]
    assert preguntar(TestClient(app, headers=LLAVE_OTRA), q)["cached"] is False
    subir(ana, "The warranty of the pump lasts 36 months.", "manual")
    nueva = preguntar(ana, q)
    assert nueva["cached"] is False and "36 months" in nueva["answer"]
