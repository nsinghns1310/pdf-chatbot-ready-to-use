import pdfplumber
import io
from typing import List


def extract_text_from_pdf(uploaded_file) -> str:
    """
    Extract all text from an uploaded PDF file.
    Handles multi-page PDFs and preserves paragraph structure.
    """
    text_pages = []

    with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
        for page_num, page in enumerate(pdf.pages, 1):
            page_text = page.extract_text()
            if page_text:
                text_pages.append(f"[Page {page_num}]\n{page_text}")

    return "\n\n".join(text_pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks by word count.
    Overlap ensures context is not lost at chunk boundaries.

    Args:
        text: Full extracted text from PDF
        chunk_size: Target words per chunk
        overlap: Words to overlap between adjacent chunks

    Returns:
        List of text chunks
    """
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # Advance by chunk_size minus overlap
        start += chunk_size - overlap

        # Safety: if overlap >= chunk_size, just advance by 1
        if chunk_size - overlap <= 0:
            start += 1

    # Filter out very short chunks (less than 20 words)
    chunks = [c for c in chunks if len(c.split()) >= 20]

    return chunks
