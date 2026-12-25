"""Empresa ficticia «Bombas del Valle»: documentos y 32 preguntas con su dato esperado.

Hay datos parecidos a propósito (dos garantías, dos plazos) y 8 preguntas que no se pueden
contestar: ahí lo correcto es decir «no sé». Para un cliente, cambia este archivo por sus casos.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Caso:
    pregunta: str
    doc_id: str | None  # None = los documentos no lo dicen
    espera: tuple[str, ...] = ()


DOCUMENTOS: dict[str, str] = {
    "garantias": "Garantías. Las bombas centrífugas tienen garantía de 24 meses contra defectos de fabricación. "
    "Los sellos mecánicos tienen garantía de 6 meses. La garantía se pierde si la bomba trabajó en seco o si un tercero abrió el motor.",
    "devoluciones": "Devoluciones. El cliente puede devolver un producto sin usar dentro de los 15 días naturales siguientes a la entrega. "
    "Se cobra un cargo de reacondicionamiento de 10%. Los pedidos especiales no tienen devolución.",
    "envios": "Envíos. En la zona metropolitana entregamos en 48 horas. Al resto del país la entrega tarda 5 días hábiles. "
    "El envío es gratis en compras mayores a $8,000 pesos.",
    "pagos": "Pagos. Aceptamos transferencia y tarjeta. Los clientes con crédito aprobado pagan a 30 días. "
    "El pago tardío genera un recargo de 3% mensual.",
    "credito": "Crédito. Para solicitar crédito se necesitan dos referencias comerciales y un año de operación. "
    "La respuesta se da en 4 días hábiles. El límite inicial es de $50,000 pesos.",
    "bv-200": "Ficha técnica BV-200. Bomba centrífuga de 2 HP, flujo máximo de 200 litros por minuto, altura máxima de 32 metros. "
    "Funciona con 220 volts. Pesa 18 kilos.",
    "bv-500": "Ficha técnica BV-500. Bomba centrífuga de 5 HP, flujo máximo de 500 litros por minuto, altura máxima de 45 metros. "
    "Funciona con 440 volts trifásicos. Pesa 41 kilos.",
    "mantenimiento": "Mantenimiento. El sello mecánico se revisa cada 3 meses y los rodamientos se engrasan cada 2,000 horas de uso. "
    "Antes de abrir la bomba se corta la energía y se cierra la válvula de succión.",
    "fallas": "Fallas comunes. Si la bomba vibra, revisa la alineación del motor. Si no levanta presión, revisa que esté cebada y que no entre aire por la succión. "
    "Si el motor se calienta, mide el voltaje.",
    "soporte": "Soporte técnico. El horario de atención es de lunes a viernes de 8:00 a 18:00. Las emergencias se atienden los sábados de 9:00 a 13:00. "
    "Una visita técnica cuesta $1,200 pesos y es gratis si la falla está cubierta por la garantía.",
    "refacciones": "Refacciones. Las refacciones de línea se entregan en 3 días. Las importadas tardan 6 semanas. "
    "El kit de sello para la BV-200 tiene la clave KS-200.",
    "vacaciones": "Política interna de vacaciones. El personal pide sus vacaciones con 20 días de anticipación al jefe directo. "
    "En diciembre sólo puede ausentarse la mitad de cada equipo.",
}

CASOS: list[Caso] = [
    Caso("¿Cuánto dura la garantía de una bomba centrífuga?", "garantias", ("24 meses",)),
    Caso("¿Qué garantía tiene el sello mecánico?", "garantias", ("6 meses",)),
    Caso("¿Qué pasa con la garantía si la bomba trabajó en seco?", "garantias", ("pierde",)),
    Caso("¿Cuántos días tengo para devolver un producto?", "devoluciones", ("15 días",)),
    Caso("¿Cuánto cobran de reacondicionamiento por una devolución?", "devoluciones", ("10%",)),
    Caso("¿En cuánto tiempo entregan en la zona metropolitana?", "envios", ("48 horas",)),
    Caso("¿Cuánto tarda la entrega al resto del país?", "envios", ("5 días",)),
    Caso("¿Desde qué monto es gratis el envío?", "envios", ("8,000",)),
    Caso("¿A cuántos días pagan los clientes con crédito?", "pagos", ("30 días",)),
    Caso("¿De cuánto es el recargo por pago tardío?", "pagos", ("3%",)),
    Caso("¿Cuántas referencias comerciales piden para dar crédito?", "credito", ("dos",)),
    Caso("¿Cuál es el límite inicial de crédito?", "credito", ("50,000",)),
    Caso("¿Cuál es el flujo máximo de la BV-200?", "bv-200", ("200 litros",)),
    Caso("¿Cuánto pesa la BV-200?", "bv-200", ("18",)),
    Caso("¿Con qué voltaje funciona la BV-500?", "bv-500", ("440",)),
    Caso("¿Cuál es la altura máxima de la BV-500?", "bv-500", ("45 metros",)),
    Caso("¿Cada cuánto se revisa el sello mecánico?", "mantenimiento", ("3 meses",)),
    Caso("¿Cada cuántas horas se engrasan los rodamientos?", "mantenimiento", ("2,000",)),
    Caso("La bomba vibra, ¿qué reviso?", "fallas", ("alineación",)),
    Caso("¿Cuál es el horario de soporte entre semana?", "soporte", ("8:00", "18:00")),
    Caso("¿Cuánto cuesta una visita técnica?", "soporte", ("1,200",)),
    Caso("¿Cuánto tardan las refacciones importadas?", "refacciones", ("6 semanas",)),
    Caso("¿Cuál es la clave del kit de sello de la BV-200?", "refacciones", ("KS-200",)),
    Caso("¿Con cuánta anticipación se piden las vacaciones?", "vacaciones", ("20 días",)),
    Caso("¿Cuánto cuesta la bomba BV-500?", None),
    Caso("¿Tienen sucursal en Monterrey?", None),
    Caso("¿Cuánto pesa la BV-900?", None),
    Caso("¿Aceptan pagos en criptomonedas?", None),
    Caso("¿Quién es el director general?", None),
    Caso("¿Cuál es la capital de Francia?", None),
    Caso("¿Cuántos empleados tiene la empresa?", None),
    Caso("¿Qué garantía tienen los tableros eléctricos?", None),
]
