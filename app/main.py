from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import init_db, get_session, SessionLocal
from app.models import Document, DocumentChunk
from app.services import parse_document, chunk_text, embed_text, cosine, classify, extract, summarize

@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    yield

app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)

class SearchRequest(BaseModel):
    query: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)

async def process_document(document_id: str):
    async with SessionLocal() as session:
        doc = await session.get(Document, document_id)
        if not doc: return
        try:
            data = Path(doc.file_path).read_bytes()
            text = parse_document(data, doc.content_type, doc.filename)
            kind = classify(text)
            doc.extracted_text = text
            doc.document_type = kind
            doc.extracted_data = extract(text, kind)
            doc.status = "processed"
            for i, content in enumerate(chunk_text(text)):
                session.add(DocumentChunk(document_id=doc.id, chunk_index=i, content=content, embedding=embed_text(content)))
            await session.commit()
        except Exception as e:
            doc.status = "failed"
            doc.extracted_data = {"error": str(e)}
            await session.commit()

@app.get(f"{settings.api_v1_prefix}/health")
async def health():
    return {"status":"ok","service":"enterprise-document-ai"}

@app.post(f"{settings.api_v1_prefix}/documents")
async def upload(background_tasks: BackgroundTasks, file: UploadFile = File(...), session: AsyncSession = Depends(get_session)):
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "File exceeds upload limit")
    upload_dir = Path(settings.upload_dir); upload_dir.mkdir(parents=True, exist_ok=True)
    safe = Path(file.filename or "upload").name
    path = upload_dir / safe; path.write_bytes(data)
    doc = Document(filename=safe, content_type=file.content_type or "application/octet-stream", file_path=str(path), status="processing")
    session.add(doc); await session.commit(); await session.refresh(doc)
    background_tasks.add_task(process_document, str(doc.id))
    return {"id":str(doc.id),"filename":doc.filename,"status":doc.status}

@app.get(f"{settings.api_v1_prefix}/documents")
async def list_docs(session: AsyncSession = Depends(get_session)):
    docs = (await session.execute(select(Document).order_by(Document.created_at.desc()))).scalars().all()
    return [{"id":str(d.id),"filename":d.filename,"status":d.status,"document_type":d.document_type} for d in docs]

@app.post(f"{settings.api_v1_prefix}/documents/{{document_id}}/extract")
async def extract_doc(document_id: str, session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    if not doc: raise HTTPException(404,"Document not found")
    if doc.status != "processed": raise HTTPException(409,f"Document status is {doc.status}")
    return {"document_id":str(doc.id),"document_type":doc.document_type,"data":doc.extracted_data}

@app.post(f"{settings.api_v1_prefix}/documents/{{document_id}}/summary")
async def summary_doc(document_id: str, session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    if not doc: raise HTTPException(404,"Document not found")
    if doc.status != "processed": raise HTTPException(409,f"Document status is {doc.status}")
    return {"document_id":str(doc.id),"summary":await summarize(doc.extracted_text)}

@app.post(f"{settings.api_v1_prefix}/search")
async def search(payload: SearchRequest, session: AsyncSession = Depends(get_session)):
    q = embed_text(payload.query)
    rows = (await session.execute(select(DocumentChunk, Document.filename).join(Document, Document.id == DocumentChunk.document_id))).all()
    scored = [{"document_id":str(c.document_id),"filename":fn,"chunk_index":c.chunk_index,"excerpt":c.content[:300],"score":round(cosine(q,c.embedding),4)} for c,fn in rows]
    return sorted(scored, key=lambda x:x["score"], reverse=True)[:payload.top_k]
