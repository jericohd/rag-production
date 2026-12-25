"""Le hace al sistema encendido las preguntas de dataset.py y falla si no llega al mínimo.

    RAG_KEY=<llave con permiso de subir> python -m evals.run_eval [--url http://localhost:8000] [--ragas]

Usa una llave de una empresa de prueba: sube los documentos ficticios a la empresa de esa llave.
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from evals.dataset import CASOS, DOCUMENTOS, Caso

# Publicar exige los tres. Fijados antes de medir; no se bajan para que pase.
MINIMOS = {"encuentra": 0.90, "contesta_bien": 0.80, "admite_no_saber": 0.85}


def _plano(t: str) -> str:
    return re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", t.lower())  # 2,000 = 2.000 = 2000


def calificar(casos: list[Caso], respuestas: list[dict]) -> dict:
    con = [(c, r) for c, r in zip(casos, respuestas) if c.doc_id]
    sin = [r for c, r in zip(casos, respuestas) if not c.doc_id]
    encuentra = [any(s["metadata"].get("doc_id") == c.doc_id for s in r["sources"]) for c, r in con]
    bien = [not r["fallback"] and all(_plano(e) in _plano(r["answer"]) for e in c.espera) for c, r in con]
    notas = {
        "encuentra": sum(encuentra) / len(con),
        "contesta_bien": sum(bien) / len(con),
        "admite_no_saber": sum(r["fallback"] for r in sin) / len(sin),
    }
    fallos = [{"pregunta": c.pregunta, "respuesta": r["answer"][:160], "encontro": e, "respaldo": r["faithfulness_score"]}
              for (c, r), b, e in zip(con, bien, encuentra) if not b]
    fallos += [{"pregunta": c.pregunta, "respuesta": r["answer"][:160], "debia": "admitir que no sabe"}
               for c, r in zip(casos, respuestas) if not c.doc_id and not r["fallback"]]
    return {"notas": notas, "aprueba": all(notas[k] >= m for k, m in MINIMOS.items()), "fallos": fallos}


def _pedir(c: httpx.Client, ruta: str, cuerpo: dict) -> dict:
    while True:
        r = c.post(ruta, json=cuerpo)
        if r.status_code != 429:
            r.raise_for_status()
            return r.json()
        time.sleep(5)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--ragas", action="store_true", help="además califica con RAGAS (usa y cobra OpenAI)")
    a = p.parse_args()
    with httpx.Client(base_url=a.url, headers={"X-API-Key": os.environ["RAG_KEY"]}, timeout=120) as c:
        for doc_id, texto in DOCUMENTOS.items():
            _pedir(c, "/v1/ingest", {"content": texto, "doc_id": doc_id})
        with ThreadPoolExecutor(4) as hilos:
            respuestas = list(hilos.map(lambda x: _pedir(c, "/v1/query", {"query": x.pregunta}), CASOS))
    informe = calificar(CASOS, respuestas)
    if a.ragas:
        from evals.ragas_evals import EvalSample, run_ragas_eval

        r = run_ragas_eval([
            EvalSample(k.pregunta, x["answer"], [s["content"] for s in x["sources"]], DOCUMENTOS[k.doc_id])
            for k, x in zip(CASOS, respuestas) if k.doc_id and x["sources"]
        ])
        informe["ragas"] = vars(r)
        informe["aprueba"] = informe["aprueba"] and r.passed()
    print(json.dumps(informe, ensure_ascii=False, indent=2))
    return 0 if informe["aprueba"] else 1


if __name__ == "__main__":
    sys.exit(main())
