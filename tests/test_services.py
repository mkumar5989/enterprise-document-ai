from app.services import classify, extract, chunk_text, embed_text

def test_invoice_classification():
    assert classify("Invoice subtotal tax total") == "invoice"

def test_resume_classification():
    assert classify("Experience Education Skills Employment") == "resume"

def test_invoice_extract():
    data = extract("Invoice No: INV-101 Total Rs. 1,250", "invoice")
    assert data["invoice_number"] == "INV-101"
    assert data["total"] == "1,250"

def test_chunking_and_embedding():
    assert len(chunk_text("a" * 2000)) >= 2
    assert len(embed_text("hello")) > 10
