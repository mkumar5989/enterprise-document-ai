# Enterprise Document AI

FastAPI-based document intelligence portfolio project.

## Features
- PDF, TXT, Markdown and image upload
- PDF text extraction
- Optional Tesseract OCR for images
- Document classification: invoice, resume, generic
- Invoice and resume entity extraction
- Local extractive summaries or optional OpenAI summaries
- Deterministic local embeddings and semantic search
- PostgreSQL persistence
- Docker Compose
- Swagger/OpenAPI
- Tests and GitHub Actions

## Run
```bash
cp .env.example .env
docker compose up --build
```

Swagger: http://localhost:8000/docs

## Main APIs
- `POST /api/v1/documents`
- `GET /api/v1/documents`
- `POST /api/v1/documents/{id}/extract`
- `POST /api/v1/documents/{id}/summary`
- `POST /api/v1/search`

Default AI mode is local and requires no key. For OpenAI:
```env
AI_PROVIDER=openai
OPENAI_API_KEY=your_key
```

> Install Tesseract in the image/container to enable image OCR.
