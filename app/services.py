import hashlib, math, re
from io import BytesIO
from pathlib import Path
from PIL import Image
from pypdf import PdfReader
import pytesseract
from openai import AsyncOpenAI
from app.config import settings

def parse_document(data: bytes, content_type: str, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if content_type == "application/pdf" or suffix == ".pdf":
        return "\n".join((p.extract_text() or "") for p in PdfReader(BytesIO(data)).pages)
    if content_type.startswith("text/") or suffix in {".txt", ".md"}:
        return data.decode("utf-8", errors="ignore")
    if content_type.startswith("image/") or suffix in {".png",".jpg",".jpeg",".webp"}:
        try:
            return pytesseract.image_to_string(Image.open(BytesIO(data)))
        except Exception as e:
            raise ValueError("Image OCR failed. Install Tesseract OCR.") from e
    raise ValueError("Unsupported file type")

def chunk_text(text: str) -> list[str]:
    s = " ".join(text.split())
    out, start = [], 0
    while start < len(s):
        end = min(start + settings.chunk_size, len(s))
        out.append(s[start:end])
        if end == len(s): break
        start = max(0, end - settings.chunk_overlap)
    return out

def embed_text(text: str) -> list[float]:
    v = [0.0] * settings.embedding_dimension
    for token in re.findall(r"[A-Za-z0-9_]+", text.lower()):
        d = hashlib.sha256(token.encode()).digest()
        i = int.from_bytes(d[:4], "big") % len(v)
        v[i] += 1.0 if d[4] % 2 == 0 else -1.0
    n = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]

def cosine(a: list[float], b: list[float]) -> float:
    return sum(x*y for x,y in zip(a,b))

def classify(text: str) -> str:
    t = text.lower()
    if sum(k in t for k in ["invoice","subtotal","tax","total","bill to"]) >= 2:
        return "invoice"
    if sum(k in t for k in ["experience","education","skills","employment"]) >= 2:
        return "resume"
    return "generic"

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?:\+?\d[\d\s().-]{8,}\d)")
AMOUNT = re.compile(r"(?:₹|Rs\.?|USD|\$)\s?([\d,]+(?:\.\d{1,2})?)", re.I)

def extract(text: str, kind: str) -> dict:
    base = {"emails": sorted(set(EMAIL.findall(text))), "phones": sorted(set(x.strip() for x in PHONE.findall(text)))}
    if kind == "invoice":
        m = re.search(r"invoice\s*(?:no|number|#)?\s*[:\-]?\s*([A-Z0-9-]+)", text, re.I)
        amounts = AMOUNT.findall(text)
        return {**base, "invoice_number": m.group(1) if m else None, "amounts": amounts, "total": amounts[-1] if amounts else None}
    if kind == "resume":
        catalog = ["Node.js","Python","FastAPI","React","MongoDB","PostgreSQL","MySQL","Redis","AWS","Docker","Kubernetes","Terraform","Microservices","System Design","RAG","MCP"]
        low = text.lower()
        return {**base, "skills": [s for s in catalog if s.lower() in low]}
    return base

async def summarize(text: str) -> str:
    if settings.ai_provider.lower() == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is required")
        client = AsyncOpenAI(api_key=settings.openai_api_key)
        r = await client.responses.create(model=settings.openai_model, instructions="Summarize accurately and concisely.", input=text[:20000])
        return r.output_text
    sentences = [s.strip() for s in text.replace("\n"," ").split(".") if s.strip()]
    return ". ".join(sentences[:5]) + ("." if sentences else "No readable content found.")
