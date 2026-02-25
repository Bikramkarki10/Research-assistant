# Research Assistant (Local RAG)

A minimal, production-ready research assistant that answers questions over local documents with citations. It runs on a laptop (≤ 8 GB RAM) using a local LLM via Ollama and an in-process Chroma vector store.

![Architecture](architecture.png)

**Features**
- Ingest `.pdf`, `.txt`, `.md` files via `/ingest`.
- Retrieve and answer with citations via `/ask`.
- Short-term session memory.
- Streamlit UI for interactive use.
- JSON + pretty logs to stdout.

**Tech Stack**
- FastAPI
- LangGraph (agent orchestration)
- Chroma (persisted to disk)
- sentence-transformers embeddings
- Ollama local LLM
- Streamlit UI

## Quickstart

**1) Install dependencies**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

**2) Start Ollama and pull a model**

```bash
ollama serve
ollama pull phi3:mini
```

**3) Run the API**

```bash
make dev
```

**4) Run the UI (optional)**

```bash
make ui
```

The UI will open at `http://localhost:8501` and the API at `http://localhost:8000`.

## Docker

```bash
docker compose up --build
```

Notes for Linux users:
- `host.docker.internal` might not resolve inside Docker. Set `OLLAMA_BASE_URL` to your host IP, or run the optional `ollama` service: `docker compose --profile ollama up`.

## API Usage

### Ingest

```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@sample_data/ai_overview.md" \
  -F "files=@sample_data/rag_notes.txt"
```

### Ask

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the RAG pipeline?"}'
```

Response example:

```json
{
  "answer": "The RAG pipeline ingests documents, embeds them, and retrieves top-k chunks before answering. [1]",
  "sources": [
    {
      "id": 1,
      "source": "rag_notes.txt",
      "chunk": "0",
      "distance": 0.12,
      "text": "RAG pipeline stages: ..."
    }
  ],
  "session_id": "d5b9a3b8-acde-4f6a-9f3b-2d6b0f5cfa3d"
}
```

## Environment

Copy `.env.example` to `.env` and adjust as needed.

**Key settings**
- `OLLAMA_BASE_URL`
- `OLLAMA_MODEL`
- `CHROMA_DIR`
- `EMBED_MODEL`

## Testing and Linting

```bash
make test
make lint
```

## Architecture

The system follows a simple RAG flow:
- Documents are chunked and embedded.
- Embeddings are stored in Chroma.
- `/ask` retrieves the most relevant chunks.
- The LLM answers with citations.
- Short-term memory is preserved per session.

## Demo Video (≤ 5 min)

Include a link here once recorded: `VIDEO_LINK_PLACEHOLDER`.

Suggested steps:
1. Run `docker compose up`.
2. Upload 2-3 files from `sample_data/`.
3. Ask a question in the UI and show citations.
4. Show `/ask` response in the terminal.
5. Stop the stack.

## Deployment (Optional)

Add deployment notes or links here if you deploy to Render, Heroku, or AWS SAM.
