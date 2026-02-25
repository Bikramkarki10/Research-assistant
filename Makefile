.PHONY: dev ui test lint

dev:
	uvicorn src.app:app --reload --host 0.0.0.0 --port 8000

ui:
	streamlit run src/ui.py --server.port 8501

test:
	pytest

lint:
	ruff check src tests
	mypy src
