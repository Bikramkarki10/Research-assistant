import pytest

from src.loaders import load_text_from_file


def test_load_text_from_txt() -> None:
    text, kind = load_text_from_file("notes.txt", b"hello world")
    assert text == "hello world"
    assert kind == "text"


def test_load_text_from_md() -> None:
    text, kind = load_text_from_file("readme.md", b"# Title")
    assert "Title" in text
    assert kind == "text"


def test_load_text_from_unsupported() -> None:
    with pytest.raises(ValueError):
        load_text_from_file("data.csv", b"a,b,c")
