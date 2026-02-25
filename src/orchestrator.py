from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, StateGraph

from .config import Settings
from .llm import OllamaClient
from .memory import MemoryMessage, SessionMemory
from .vector_store import RetrievedChunk, VectorStore


SYSTEM_PROMPT = """You are a precise research assistant. Use ONLY the provided sources.
If the sources do not contain the answer, say you do not have enough information.
Cite sources using [source_id] brackets after each relevant sentence.
"""


@dataclass
class AnswerResult:
    answer: str
    sources: list[RetrievedChunk]


class GraphState(TypedDict):
    question: str
    session_id: str
    history: list[MemoryMessage]
    chunks: list[RetrievedChunk]
    answer: str
    top_k: int


def _format_history(history: list[MemoryMessage]) -> str:
    if not history:
        return ""
    lines = ["Conversation:"]
    for msg in history:
        lines.append(f"{msg.role.title()}: {msg.content}")
    return "\n".join(lines)


def _format_sources(chunks: list[RetrievedChunk]) -> str:
    lines = ["Sources:"]
    for idx, chunk in enumerate(chunks, start=1):
        label = chunk.metadata.get("source", "unknown")
        chunk_ref = chunk.metadata.get("chunk", "0")
        lines.append(f"[{idx}] ({label}#chunk{chunk_ref}) {chunk.text}")
    return "\n".join(lines)


def _build_prompt(question: str, history: list[MemoryMessage], chunks: list[RetrievedChunk]) -> str:
    parts = [SYSTEM_PROMPT]
    history_block = _format_history(history)
    if history_block:
        parts.append(history_block)
    parts.append(_format_sources(chunks))
    parts.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(parts)


class RagOrchestrator:
    def __init__(self, settings: Settings, store: VectorStore, llm: OllamaClient, memory: SessionMemory) -> None:
        self._settings = settings
        self._store = store
        self._llm = llm
        self._memory = memory
        self._graph = self._build_graph()

    def answer(self, question: str, session_id: str, top_k: int | None = None) -> AnswerResult:
        history = self._memory.get_history(session_id)
        state: GraphState = {
            "question": question,
            "session_id": session_id,
            "history": history,
            "chunks": [],
            "answer": "",
            "top_k": top_k or self._settings.top_k,
        }
        result = self._graph.invoke(state)
        return AnswerResult(answer=result["answer"], sources=result["chunks"])

    def _build_graph(self):
        graph: StateGraph[GraphState] = StateGraph(GraphState)

        def retrieve(state: GraphState) -> dict:
            chunks = self._store.query(state["question"], state["top_k"])
            return {"chunks": chunks}

        def generate(state: GraphState) -> dict:
            if not state["chunks"]:
                response = "I do not have enough information in the provided documents to answer that."
                return {"answer": response}
            prompt = _build_prompt(state["question"], state["history"], state["chunks"])
            response = self._llm.generate(prompt)
            return {"answer": response}

        def remember(state: GraphState) -> dict:
            self._memory.append(state["session_id"], "user", state["question"])
            self._memory.append(state["session_id"], "assistant", state["answer"])
            updated_history = self._memory.get_history(state["session_id"])
            return {"history": updated_history}

        graph.add_node("retrieve", retrieve)
        graph.add_node("generate", generate)
        graph.add_node("remember", remember)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", "remember")
        graph.add_edge("remember", END)
        return graph.compile()


def build_sources_payload(chunks: list[RetrievedChunk]) -> list[dict]:
    payload: list[dict] = []
    for idx, chunk in enumerate(chunks, start=1):
        text = chunk.text
        if len(text) > 500:
            text = f"{text[:500]}..."
        payload.append(
            {
                "id": idx,
                "source": chunk.metadata.get("source", "unknown"),
                "chunk": chunk.metadata.get("chunk", "0"),
                "distance": chunk.distance,
                "text": text,
            }
        )
    return payload
