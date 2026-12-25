"""Mide al verificador con respuestas ya calificadas a mano (calibracion.json). Cambia el archivo por tus casos.

    python -m evals.calibrar        # no usa servicios ni llaves
"""

import json
from pathlib import Path

from config import settings
from evals.hallucination_detector import HallucinationDetector
from evals.online_evaluator import OnlineEvaluator


def main() -> None:
    casos = json.loads(Path(__file__).with_name("calibracion.json").read_text())
    ev = OnlineEvaluator(HallucinationDetector(settings.nli_model, settings.faithfulness_threshold))
    pasa = [ev.evaluate(c["pregunta"], c["respuesta"], c["contextos"]).is_faithful for c in casos]
    for correcta, texto in ((True, "correctas entregadas"), (False, "falsas entregadas")):
        grupo = [p for c, p in zip(casos, pasa) if c["correcta"] is correcta]
        print(f"{texto}: {sum(grupo)} de {len(grupo)}")
    for c, p in zip(casos, pasa):
        if p is not c["correcta"]:
            print(("RECHAZA correcta: " if c["correcta"] else "ENTREGA falsa: ") + f"{c['pregunta']} → {c['respuesta'][:90]}")


if __name__ == "__main__":
    main()
