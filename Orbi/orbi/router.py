"""Enrutador mixto: reglas fiables, con clasificación LLM opcional para casos ambiguos."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal
import re

from pydantic import BaseModel, Field

from .models import ModelManager
from .files import normalize


class RouteSchema(BaseModel):
    intent: Literal["search", "qa", "list", "open", "move", "help"] = Field(description="Operación solicitada")
    query: str = Field(description="Asunto que quiere encontrar o explicar el usuario")
    target: str = Field(default="", description="Ruta de archivo o referencia al resultado previo")
    destination: str = Field(default="", description="Ruta de destino para operaciones de mover")


@dataclass
class Route:
    intent: str
    query: str
    target: str = ""
    destination: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def heuristic_route(question: str) -> Route:
    raw = question.strip()
    low = normalize(raw)
    if not low or low in {"ayuda", "help", "?", "comandos"}:
        return Route("help", raw)
    if re.match(r"^(abre|abrir|open|abre el|abre la)\b", low):
        return Route("open", raw, target=re.sub(r"^\s*(abre|abrir|open)\s+", "", raw, flags=re.I))
    match = re.match(r"^\s*(?:mueve|mover|move|renombra|renombrar)\s+(.+?)\s+(?:->|a|hacia|to)\s+(.+)\s*$", raw, re.I)
    if match:
        return Route("move", raw, target=match.group(1), destination=match.group(2))
    if re.match(r"^(lista|listar|list|mostrar archivos|muestra archivos|que archivos hay)\b", low):
        return Route("list", raw)
    if re.match(r"^(busca|buscar|encuentra|encontrar|localiza|find|search)\b", low):
        return Route("search", raw)
    if re.search(r"\b(que dice|que contiene|explica|explicar|resume|resumir|resumelo|resumirlo|resumen|segun|what does|summarize|explain|answer)\b", low):
        return Route("qa", raw)
    return Route("search", raw)


def decide_route(question: str, models: ModelManager, history: list[dict] | None = None) -> Route:
    base = heuristic_route(question)
    # Las acciones tienen rutas claras; jamás sobreescribirlas por especulación del LLM.
    if base.intent in {"open", "move", "help", "list"}:
        return base
    # Las rutas explícitas de búsqueda y preguntas documentales se resuelven sin gastar CPU.
    # Para frases ambiguas se intenta clasificación estructurada con el LLM.
    low = normalize(question)
    if any(w in low for w in ("busca", "encuentra", "localiza", "archivo", "pdf", "notebook", "find ", "search ")):
        return base
    if base.intent == "qa":
        return base
    chat = models.get_chat()
    if chat is None:
        return base
    try:
        system = ("You classify user requests for a Linux file assistant. "
                  "Allowed intents: search, qa, list, open, move, help. "
                  "For 'search' find filenames, documents, notes and code. "
                  "For 'qa' answer questions about local files. Never invent paths. "
                  "Return a short query without unrelated explanation.")
        structured = chat.with_structured_output(RouteSchema, method="json_schema")
        response = structured.invoke([
            ("system", system),
            ("human", question[:500]),
        ])
        route = Route(**response.model_dump()) if isinstance(response, RouteSchema) else Route(**response)
        # Nunca permitir que clasificación libre autorice operaciones físicas.
        if route.intent in {"open", "move"}:
            return base
        route.query = route.query or question
        return route
    except Exception:
        return base
