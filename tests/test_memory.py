from src.memory import SessionMemory


def test_session_memory_append_and_get() -> None:
    memory = SessionMemory(max_history=2)
    memory.append("abc", "user", "Hello")
    memory.append("abc", "assistant", "Hi")
    history = memory.get_history("abc")
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[1].content == "Hi"


def test_session_memory_max_history() -> None:
    memory = SessionMemory(max_history=1)
    memory.append("xyz", "user", "First")
    memory.append("xyz", "assistant", "Second")
    history = memory.get_history("xyz")
    assert len(history) == 1
    assert history[0].content == "Second"
