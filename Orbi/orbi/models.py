"""Clientes Ollama desacoplados; sin llamadas de red al importar el paquete."""
from __future__ import annotations

import json
from urllib.request import urlopen
from .config import Settings


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._chat = None
        self._embedding = None
        self.selected_model = settings.llm_model

    def available_models(self) -> set[str]:
        try:
            with urlopen(self.settings.ollama_url + "/api/tags", timeout=2) as response:
                data = json.load(response)
            return {m.get("name", "") for m in data.get("models", [])}
        except Exception:
            return set()

    def get_chat(self):
        if not self.settings.llm_enabled:
            return None
        if self._chat is not None:
            return self._chat
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            return None
        available = self.available_models()
        candidate = next((m for m in (self.settings.llm_model, self.settings.fallback_model)
                          if m in available), None)
        if candidate is None:
            return None
        self.selected_model = candidate
        self._chat = ChatOllama(
            model=candidate,
            base_url=self.settings.ollama_url,
            temperature=0,
            num_ctx=self.settings.num_ctx,
            num_predict=384,
            reasoning=False,  # evita cadenas de pensamiento largas en CPU; Ollama: think=false
            keep_alive="1m",
        )
        return self._chat

    def get_embeddings(self):
        if not self.settings.embeddings_enabled:
            return None
        if self._embedding is not None:
            return self._embedding
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError:
            return None
        if self.settings.embedding_model not in self.available_models():
            return None
        # keep_alive=0 libera el modelo tras cada llamada; útil en equipos con 8 GB de RAM.
        self._embedding = OllamaEmbeddings(
            model=self.settings.embedding_model,
            base_url=self.settings.ollama_url,
            keep_alive=0,
            num_ctx=1024,
        )
        return self._embedding

    def generate(self, system: str, user: str, history: list[dict] | None = None) -> str | None:
        chat = self.get_chat()
        if chat is None:
            return None
        from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
        messages = [SystemMessage(content=system)]
        for item in (history or [])[-4:]:
            text = item.get("content", "")[:450]
            messages.append(HumanMessage(content=text) if item.get("role") == "user"
                            else AIMessage(content=text))
        messages.append(HumanMessage(content=user))
        try:
            response = chat.invoke(messages)
            content = response.content
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return " ".join(str(item.get("text", "")) for item in content if isinstance(item, dict)).strip()
            return str(content).strip()
        except Exception:
            return None
