from src.chunking import chunk_text


def test_chunk_text_basic() -> None:
    text = "one two three four five six"
    chunks = chunk_text(text, max_tokens=3, overlap=1)
    assert chunks == ["one two three", "three four five", "five six"]


def test_chunk_text_empty() -> None:
    assert chunk_text("   ", max_tokens=5, overlap=1) == []
