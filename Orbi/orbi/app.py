"""Fachada de uso compartida por CLI y GUI: un solo motor LangGraph."""
from __future__ import annotations

from .config import Settings, load_settings
from .files import FileTools
from .models import ModelManager
from .retrieval import Retriever
from .storage import Store


class OrbiService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self.store = Store(self.settings.db_path)
        self.models = ModelManager(self.settings)
        self.tools = FileTools(self.settings, self.store)
        self.retriever = Retriever(self.settings, self.store, self.tools, self.models)
        from .graph import OrbiGraph  # importar LangGraph solo al necesitar ejecutar el agente
        self.agent = OrbiGraph(self.store, self.tools, self.retriever, self.models)

    def ask(self, question: str, session_id: str = "default") -> dict:
        if not question.strip():
            return {"reply": "Escribe una pregunta.", "intent": "help", "files": [], "model": ""}
        return self.agent.run(question.strip(), session_id)

    def index(self, *, skip_embeddings: bool = False, progress=None) -> dict:
        return self.retriever.index(progress, skip_embeddings=skip_embeddings)
