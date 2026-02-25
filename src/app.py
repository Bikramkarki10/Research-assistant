from __future__ import annotations

import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile

from .chunking import chunk_text
from .config import get_settings
from .llm import OllamaClient
from .loaders import load_text_from_file
from .logging_config import get_logger, setup_logging
from .memory import SessionMemory
from .orchestrator import RagOrchestrator, build_sources_payload
from .schemas import AskRequest, AskResponse, IngestResponse, SourceItem
from .vector_store import ChromaVectorStore, DocumentChunk


def create_app() -> FastAPI:
    settings = get_settings()
    setup_logging()
    logger = get_logger("app")

    store = ChromaVectorStore(
        persist_dir=settings.chroma_dir,
        collection_name=settings.collection_name,
        embed_model=settings.embed_model,
    )
    memory = SessionMemory(settings.max_history)
    llm = OllamaClient(settings.ollama_base_url, settings.ollama_model, settings.request_timeout)
    orchestrator = RagOrchestrator(settings, store, llm, memory)

    app = FastAPI(title=settings.app_name)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(files: list[UploadFile] = File(...)) -> IngestResponse:
        if not files:
            raise HTTPException(status_code=400, detail="No files uploaded")

        added_chunks = 0
        filenames: list[str] = []

        for file in files:
            data = await file.read()
            try:
                text, _ = load_text_from_file(file.filename, data)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
            docs: list[DocumentChunk] = []
            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                docs.append(
                    DocumentChunk(
                        text=chunk,
                        metadata={"source": file.filename, "chunk": str(idx)},
                    )
                )
            added = store.add_documents(docs)
            added_chunks += added
            filenames.append(file.filename)
            logger.info("Ingested %s chunks from %s", added, file.filename)

        return IngestResponse(added_chunks=added_chunks, files=filenames)

    @app.post("/ask", response_model=AskResponse)
    async def ask(payload: AskRequest) -> AskResponse:
        session_id = payload.session_id or str(uuid.uuid4())
        logger.info("Question received", extra={"session_id": session_id})
        result = orchestrator.answer(payload.question, session_id, payload.top_k)
        sources_payload = [SourceItem(**item) for item in build_sources_payload(result.sources)]
        return AskResponse(answer=result.answer, sources=sources_payload, session_id=session_id)

    return app


app = create_app()
