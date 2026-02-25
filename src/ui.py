from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")


st.set_page_config(page_title="Research Assistant", layout="wide")

st.title("Research Assistant")
st.caption("Ask questions over your local documents with citations.")

if "session_id" not in st.session_state:
    st.session_state["session_id"] = None


st.subheader("1) Ingest Documents")
uploaded_files = st.file_uploader(
    "Upload .pdf, .txt, or .md files", type=["pdf", "txt", "md"], accept_multiple_files=True
)

if st.button("Ingest", disabled=not uploaded_files):
    files_payload = []
    for f in uploaded_files or []:
        files_payload.append(("files", (f.name, f.getvalue(), f.type)))

    with st.spinner("Uploading and embedding..."):
        resp = requests.post(f"{API_URL}/ingest", files=files_payload, timeout=120)
        if resp.status_code != 200:
            st.error(resp.text)
        else:
            data = resp.json()
            st.success(f"Added {data['added_chunks']} chunks from {len(data['files'])} files")


st.subheader("2) Ask")
question = st.text_input("Your question")

if st.button("Ask", disabled=not question.strip()):
    payload: dict[str, Any] = {"question": question.strip()}
    if st.session_state["session_id"]:
        payload["session_id"] = st.session_state["session_id"]

    with st.spinner("Thinking..."):
        resp = requests.post(f"{API_URL}/ask", json=payload, timeout=120)
        if resp.status_code != 200:
            st.error(resp.text)
        else:
            data = resp.json()
            st.session_state["session_id"] = data.get("session_id")
            st.markdown("**Answer**")
            st.write(data.get("answer", ""))
            st.markdown("**Sources**")
            sources: list[dict[str, Any]] = data.get("sources", [])
            for src in sources:
                st.markdown(f"- `{src['source']}#chunk{src['chunk']}` (dist={src['distance']:.4f})")
                st.caption(src["text"])
