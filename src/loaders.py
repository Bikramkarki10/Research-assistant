from __future__ import annotations

import io
import os

from pypdf import PdfReader


def load_text_from_file(filename: str, data: bytes) -> tuple[str, str]:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text, "pdf"
    if ext in {".txt", ".md"}:
        try:
            return data.decode("utf-8"), "text"
        except UnicodeDecodeError:
            return data.decode("latin-1"), "text"
    raise ValueError(f"Unsupported file type: {ext}")
