import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, List

# NOTE: This script expects a PDF library such as pdfplumber to be installed:
#   pip install pdfplumber
# For scanned PDFs, you may also need OCR (e.g., pytesseract + pdf2image),
# which is not included here to keep the example simple.

import pdfplumber  # type: ignore[import]


RAW_DATA_DIR = Path("raw_data")
OUTPUT_DIR = Path("data")
EXTRACTED_DIR = OUTPUT_DIR / "extracted_pages"
CHUNKS_PATH = OUTPUT_DIR / "rulebook_chunks.jsonl"


@dataclass
class PageText:
    doc_id: str
    doc_title: str
    page_number: int  # 1-based
    text: str


@dataclass
class ChunkRecord:
    doc_id: str
    doc_title: str
    chunk_id: str
    page_start: int
    page_end: int
    position_in_doc: int  # 0-based index of the chunk in the document
    text: str


def iter_pdf_pages(pdf_path: Path) -> Iterator[PageText]:
    """Yield PageText for each page in a PDF file."""
    doc_id = pdf_path.stem
    doc_title = pdf_path.stem  # you can customize this if you have nicer titles

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):  # pages are 1-based
            text = page.extract_text() or ""
            # Basic cleanup: strip extra whitespace
            text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            if not text:
                # Page may be scanned-only; you could plug in OCR here later.
                continue
            yield PageText(
                doc_id=doc_id,
                doc_title=doc_title,
                page_number=i,
                text=text,
            )


def save_extracted_pages(pages: List[PageText], out_path: Path) -> None:
    """Save per-page extraction as JSONL for inspection/debugging."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")


def chunk_document(pages: List[PageText],
                   max_chars: int = 1000,
                   overlap_chars: int = 200) -> List[ChunkRecord]:
    """Chunk a document's pages into overlapping character-based chunks.

    This is simple but works reasonably well for rulebook text.
    """
    if not pages:
        return []

    # Concatenate pages with markers so we can track approximate page ranges.
    full_text_parts = []
    page_offsets = []  # (start_char_index, page_number)
    current_pos = 0

    for page in pages:
        page_offsets.append((current_pos, page.page_number))
        full_text_parts.append(page.text + "\n\n")
        current_pos += len(full_text_parts[-1])

    full_text = "".join(full_text_parts)

    chunks: List[ChunkRecord] = []
    start = 0
    chunk_idx = 0
    doc_id = pages[0].doc_id
    doc_title = pages[0].doc_title

    while start < len(full_text):
        end = min(start + max_chars, len(full_text))
        chunk_text = full_text[start:end].strip()
        if not chunk_text:
            break

        # Estimate page range for this chunk using page_offsets.
        def page_for_pos(pos: int) -> int:
            last_page = pages[-1].page_number
            for offset, page_no in reversed(page_offsets):
                if pos >= offset:
                    return page_no
            return last_page

        page_start = page_for_pos(start)
        page_end = page_for_pos(end)

        chunk_id = f"{doc_id}_chunk_{chunk_idx:04d}"
        chunks.append(
            ChunkRecord(
                doc_id=doc_id,
                doc_title=doc_title,
                chunk_id=chunk_id,
                page_start=page_start,
                page_end=page_end,
                position_in_doc=chunk_idx,
                text=chunk_text,
            )
        )

        chunk_idx += 1
        if end == len(full_text):
            break
        start = max(0, end - overlap_chars)

    return chunks


def build_dataset(raw_dir: Path = RAW_DATA_DIR) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks: List[ChunkRecord] = []

    for pdf_name in os.listdir(raw_dir):
        pdf_path = raw_dir / pdf_name
        if not pdf_path.suffix.lower() == ".pdf":
            continue

        print(f"Processing {pdf_path}...")
        pages = list(iter_pdf_pages(pdf_path))
        if not pages:
            print(f"  Warning: no text extracted from {pdf_path} (possibly scanned-only).")
            continue

        # Save per-document page-level extraction for debugging.
        extracted_out = EXTRACTED_DIR / f"{pdf_path.stem}_pages.jsonl"
        save_extracted_pages(pages, extracted_out)

        # Chunk the document.
        doc_chunks = chunk_document(pages)
        print(f"  Extracted {len(pages)} pages, produced {len(doc_chunks)} chunks.")
        all_chunks.extend(doc_chunks)

    # Write final dataset as JSONL.
    if not all_chunks:
        print("No chunks produced. Check your PDFs and extraction settings.")
        return

    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for rec in all_chunks:
            f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")

    print(f"Wrote {len(all_chunks)} chunks to {CHUNKS_PATH}")


if __name__ == "__main__":
    build_dataset()
