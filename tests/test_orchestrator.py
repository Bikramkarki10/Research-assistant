from dataclasses import dataclass

from src.config import Settings
from src.memory import SessionMemory
from src.orchestrator import RagOrchestrator
from src.vector_store import RetrievedChunk


@dataclass
class FakeStore:
    def query(self, query_text: str, top_k: int):
        return [
            RetrievedChunk(
                chunk_id="1",
                text="The sky is blue.",
                metadata={"source": "demo.txt", "chunk": "0"},
                distance=0.1,
            )
        ]


@dataclass
class FakeLLM:
    def generate(self, prompt: str):
        return "The sky is blue. [1]"


def test_orchestrator_answer_updates_memory() -> None:
    settings = Settings()
    store = FakeStore()
    llm = FakeLLM()
    memory = SessionMemory(max_history=4)

    orchestrator = RagOrchestrator(settings, store, llm, memory)
    result = orchestrator.answer("Why is the sky blue?", "sess-1")

    assert "[1]" in result.answer
    history = memory.get_history("sess-1")
    assert len(history) == 2
    assert history[0].role == "user"
