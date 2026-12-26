"""OpenAI de mentira para correr el sistema entero sin llave ni costo.

Embeddings: bolsa de palabras. Respuestas: la frase del documento que más palabras comparte con la
pregunta. Prueba que las piezas funcionan armadas; NO mide la calidad de un modelo real.
"""

import json
import re
import threading
import unicodedata
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")
VACIAS = set("a al con cual cuanto cuantos cuanta cuantas cuando como de del donde el en es la las lo los para por "
             "que quien se si su sus tiene tienen un una y the is what how of".split())


def palabras(t: str) -> list[str]:
    plano = unicodedata.normalize("NFD", t.lower()).encode("ascii", "ignore").decode()
    return [w[:6] for w in re.findall(r"\w+", plano) if w not in VACIAS]


def embeber(t: str) -> list[float]:
    v = [0.0] * 512
    for w in palabras(t):
        v[zlib.crc32(w.encode()) % 512] += 1.0
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else [1.0] + [0.0] * 511


def contestar(sistema: str, usuario: str) -> str:
    docs, pregunta = usuario.split("</documents>")
    q = set(palabras(pregunta))
    frases = re.split(r"(?<=[.])\s+", docs.replace("<documents>", ""))
    return max(frases, key=lambda f: len(q & set(palabras(f)))).strip()


class Falso(BaseHTTPRequestHandler):
    embeber = staticmethod(embeber)
    contestar = staticmethod(contestar)

    def log_message(self, *a):
        pass

    def _json(self, d):
        b = json.dumps(d).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._json({"id": self.path.rsplit("/", 1)[-1], "object": "model", "created": 0, "owned_by": "falso"})

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        uso = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
        if self.path.endswith("/embeddings"):
            e = d["input"] if isinstance(d["input"], list) else [d["input"]]
            textos = [x if isinstance(x, str) else _ENC.decode(x) for x in e]
            return self._json({"object": "list", "model": d["model"], "usage": uso, "data": [
                {"object": "embedding", "index": i, "embedding": self.embeber(t)} for i, t in enumerate(textos)]})
        texto = self.contestar(*(m["content"] for m in d["messages"][:2]))
        base = {"id": "x", "created": 0, "model": d["model"]}
        if not d.get("stream"):
            return self._json({**base, "object": "chat.completion", "usage": uso, "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": texto}}]})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        trozo = {**base, "object": "chat.completion.chunk"}
        for t in re.findall(r"\S+\s*", texto):
            self.wfile.write(f"data: {json.dumps({**trozo, 'choices': [{'index': 0, 'delta': {'content': t}}]})}\n\n".encode())
        self.wfile.write(f"data: {json.dumps({**trozo, 'choices': [], 'usage': uso})}\n\ndata: [DONE]\n\n".encode())


def servir(clase=Falso, puerto=0, host="127.0.0.1") -> ThreadingHTTPServer:
    s = ThreadingHTTPServer((host, puerto), clase)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


if __name__ == "__main__":  # python -m tests.openai_falso: para probar la instalación con Docker sin llave
    servir(puerto=9000, host="0.0.0.0")
    threading.Event().wait()
