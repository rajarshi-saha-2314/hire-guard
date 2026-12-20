# HireGuard developer commands. All backend commands run inside backend/ via uv.
BACKEND = cd backend &&

.PHONY: install up stack down dev migrate test test-docker lint format train ingest ingest-docker review-reports eval eval-llm frontend

install:            ## Install backend + frontend dependencies
	$(BACKEND) uv sync
	cd frontend && npm install

up:                 ## Start Postgres + Redis (for running the API/frontend natively)
	docker compose up -d postgres redis

stack:              ## Build and start everything in Docker: http://localhost:3000
	docker compose up -d --build

down:
	docker compose down

migrate:            ## Apply database migrations
	$(BACKEND) uv run alembic upgrade head

dev: up migrate     ## Run the API with auto-reload
	$(BACKEND) uv run uvicorn app.main:app --reload --port 8000

frontend:           ## Run the Next.js dev server
	cd frontend && npm run dev

test:
	$(BACKEND) uv run pytest

test-docker:        ## Run the tests inside Linux (for Windows machines with Smart App Control)
	docker compose run --rm backend-dev pytest -q

lint:
	$(BACKEND) uv run ruff check . && uv run ruff format --check .

format:
	$(BACKEND) uv run ruff check --fix . && uv run ruff format .

train:              ## Train the TF-IDF + LogisticRegression model
	$(BACKEND) uv run python -m scripts.train_model

ingest:             ## Embed pattern docs + training-split frauds into pgvector
	$(BACKEND) uv run python -m scripts.ingest_kb

ingest-docker:      ## Same as ingest, inside Linux (Windows with Smart App Control)
	docker compose run --rm backend-dev python -m scripts.ingest_kb

review-reports:     ## List user reports waiting for review (approve/reject: see the script)
	$(BACKEND) uv run python -m scripts.review_reports list

eval:               ## Offline evals that need no API key
	$(BACKEND) uv run python -m scripts.eval_rag
	$(BACKEND) uv run python -m scripts.eval_pipeline --no-llm

eval-llm:           ## Paid evals (needs an LLM key). Never run in CI.
	$(BACKEND) uv run python -m scripts.eval_pipeline --sample 200
	$(BACKEND) uv sync --group eval && uv run --group eval python -m scripts.eval_ragas
