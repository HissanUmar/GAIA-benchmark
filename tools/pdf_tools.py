"""
File reading tools: PDF, Word, Excel, and images.
All readers return plain text that the agent can reason over.
"""

import base64
import os

import pymupdf as fitz
import pdfplumber
import ollama
import requests
from docx import Document
import pandas as pd
from openpyxl import load_workbook

from config import OLLAMA_HOST, OCR_MODEL


# ==================================================
# PDF
# ==================================================

def _extract_text_pymupdf(pdf_path: str) -> tuple[str, int]:
    """Return (text, char_count). Char count used to decide if text layer exists."""
    doc = fitz.open(pdf_path)
    text_parts = []
    for page in doc:
        text_parts.append(page.get_text("text"))
    doc.close()
    text = "\n".join(text_parts)
    return text, len(text.strip())


def _extract_tables_pdfplumber(pdf_path: str) -> str:
    """Extract tables as pipe-separated rows."""
    table_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    cleaned = [str(c).strip() if c else "" for c in row]
                    if any(cleaned):
                        table_parts.append(" | ".join(cleaned))
    return "\n".join(table_parts)


def _extract_text_reordered(pdf_path: str) -> str:
    """Use pdfplumber coordinates to sort text in reading order.
    Helps with multi-column PDFs where PyMuPDF scrambles columns."""
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            chars = page.chars
            if not chars:
                continue
            sorted_chars = sorted(chars, key=lambda c: (round(c['top'], 1), c['x0']))
            line = ""
            prev_top = None
            for ch in sorted_chars:
                curr_top = round(ch['top'], 1)
                if prev_top is not None and abs(curr_top - prev_top) > 1:
                    text_parts.append(line)
                    line = ""
                line += ch.get('text', '')
                prev_top = curr_top
            if line:
                text_parts.append(line)
    return "\n".join(text_parts)


def _extract_pdf_with_glm_ocr(pdf_path: str) -> str:
    """Render each PDF page to an image and send to glm-ocr."""
    client = ollama.Client(host=OLLAMA_HOST)
    doc = fitz.open(pdf_path)
    results = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=200)
        img_bytes = pix.tobytes("png")

        response = client.chat(
            model=OCR_MODEL,
            messages=[{
                "role": "user",
                "content": "Text Recognition: Extract all text from this document page. Preserve tables and layout as much as possible.",
                "images": [img_bytes],
            }],
            options={"num_ctx": 8192},
        )
        results.append(f"--- Page {page_num + 1} ---\n{response.message.content}")

    doc.close()
    return "\n\n".join(results)


def read_pdf(pdf_path: str) -> str:
    """Read a PDF and return its full text content.
    Uses a three-layer fallback: PyMuPDF -> pdfplumber -> glm-ocr.

    Args:
        pdf_path: Path to the PDF file.
    """
    if not os.path.exists(pdf_path):
        return f"File not found: {pdf_path}"

    # Layer 1: fast text extraction
    text, char_count = _extract_text_pymupdf(pdf_path)

    if char_count > 50:
        tables = _extract_tables_pdfplumber(pdf_path)
        if tables:
            return f"{text}\n\n--- Tables ---\n{tables}"

        lines = [l for l in text.split("\n") if l.strip()]
        if lines and sum(len(l) for l in lines) / len(lines) < 15:
            reordered = _extract_text_reordered(pdf_path)
            if len(reordered.strip()) > char_count * 0.8:
                return reordered
        return text

    # Layer 2b: text layer exists but extraction failed badly
    reordered = _extract_text_reordered(pdf_path)
    if len(reordered.strip()) > 50:
        return reordered

    # Layer 3: no text layer — visual fallback
    return _extract_pdf_with_glm_ocr(pdf_path)


# ==================================================
# Word documents (.docx)
# ==================================================

def read_docx(file_path: str) -> str:
    """Read a .docx file and return its text content.

    Extracts body paragraphs and tables. Headers/footers are ignored.

    Args:
        file_path: Path to the .docx file.
    """
    if not os.path.exists(file_path):
        return f"File not found: {file_path}"

    try:
        doc = Document(file_path)
    except Exception as e:
        return f"Failed to open .docx: {type(e).__name__}: {e}"

    # Walk the body in document order so tables stay under their headings.
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    parts = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(child, doc).text
            if text.strip():
                parts.append(text.strip())
        elif tag == "tbl":
            parts.append("[table]")
            for row in Table(child, doc).rows:
                cells, seen = [], set()
                for cell in row.cells:
                    if id(cell._tc) in seen:  # merged cells repeat the same element
                        continue
                    seen.add(id(cell._tc))
                    cells.append(cell.text.strip())
                if any(cells):
                    parts.append(" | ".join(cells))
            parts.append("[/table]")

    if not parts:
        return "Document contained no readable text."

    return "\n".join(parts)


# ==================================================
# Spreadsheets (.xlsx)
# ==================================================

def read_excel(file_path: str) -> str:
    """Read an .xlsx file and return all sheets as text.

    Includes cell fill colors (hex) when present, which some GAIA tasks
    depend on (e.g. "green cells are owned by X").

    Args:
        file_path: Path to the .xlsx file.
    """
    if not os.path.exists(file_path):
        return f"File not found: {file_path}"

    try:
        wb = load_workbook(file_path, data_only=True)
    except Exception as e:
        return f"Failed to open .xlsx: {type(e).__name__}: {e}"

    parts = []
    for ws in wb.worksheets:
        parts.append(f"--- Sheet: {ws.title} ({ws.max_row} rows × {ws.max_column} cols) ---")

        for row in ws.iter_rows():
            row_cells = []
            for cell in row:
                value = cell.value
                fill = cell.fill
                color = ""
                try:
                    if fill and fill.start_color and fill.start_color.rgb:
                        rgb = fill.start_color.rgb
                        if isinstance(rgb, str) and rgb not in ("00000000", ""):
                            color = f" [fill:{rgb}]"
                except Exception:
                    pass

                if value is None and not color:
                    row_cells.append("")
                else:
                    row_cells.append(f"{value if value is not None else ''}{color}")

            if any(c.strip() for c in row_cells):
                parts.append(" | ".join(row_cells))

    output = "\n".join(parts)
    if len(output) > 6000:
        output = output[:6000] + f"\n... (truncated, {len(output)} chars total)"
    return output


# ==================================================
# Images (OCR via glm-ocr)
# ==================================================

def read_image(image_path: str) -> str:
    """Extract text from an image using glm-ocr.

    This performs OCR only — it does not describe image content or interpret
    visual semantics (e.g. a chess position). For text-bearing images
    (screenshots, scanned pages, diagrams with labels), this works well.

    Args:
        image_path: Path to the image file.
    """
    if not os.path.exists(image_path):
        return f"File not found: {image_path}"

    try:
        with open(image_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")
    except Exception as e:
        return f"Failed to read image: {type(e).__name__}: {e}"

    try:
        response = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OCR_MODEL,
                "prompt": "Text Recognition: Extract all text from this image.",
                "images": [img_b64],
                "stream": False,
                "options": {"num_ctx": 8192},
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("response", "").strip()
        return text if text else "No text detected in image."
    except Exception as e:
        return f"OCR failed: {type(e).__name__}: {e}"