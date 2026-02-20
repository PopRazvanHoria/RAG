import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from docx import Document  # type: ignore[import]
from docx.shared import Pt  # type: ignore[import]
from pptx import Presentation  # type: ignore[import]


data_dir = Path("data")
raw_dir = Path("raw_data")
results_dir = Path("results")
eval_dir = Path("eval")

PROJECT_TITLE = "RAG Campus Rulebook Chatbot"
AUTHOR_NAME = "Razvan-Horia Pop"
AUTHOR_AFFILIATION = "University of Bucharest"
AUTHOR_EMAIL = "poprazvanhoria@gmail.com"

QUESTIONS_PATH = eval_dir / "questions.json"
RAG_CONTEXT_PATH = results_dir / "rag_context.jsonl"
CHUNKS_PATH = data_dir / "rulebook_chunks.jsonl"

OUT_PAPER = Path("IRTM_RAG_Paper.docx")
OUT_SLIDES = Path("IRTM_RAG_Presentation.pptx")


@dataclass
class Question:
    id: str
    type: str
    query: str


def load_questions() -> List[Question]:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        arr = json.load(f)
    return [Question(**x) for x in arr]


def load_rag_context() -> List[dict]:
    if not RAG_CONTEXT_PATH.exists():
        return []
    rows: List[dict] = []
    with RAG_CONTEXT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def dataset_stats() -> Dict[str, int]:
    stats: Dict[str, int] = {}
    if not CHUNKS_PATH.exists():
        return stats
    with CHUNKS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            doc_id = rec.get("doc_id", "unknown")
            stats[doc_id] = stats.get(doc_id, 0) + 1
    return dict(sorted(stats.items(), key=lambda kv: kv[1], reverse=True))


def set_doc_defaults(doc: Document) -> None:
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(11)


def build_paper() -> None:
    questions = load_questions()
    rag_rows = load_rag_context()
    stats = dataset_stats()

    doc = Document()
    set_doc_defaults(doc)

    # Title block
    doc.add_paragraph(PROJECT_TITLE)
    doc.add_paragraph(f"Author: {AUTHOR_NAME}")
    doc.add_paragraph(f"Affiliation: {AUTHOR_AFFILIATION}")
    doc.add_paragraph(f"Email: {AUTHOR_EMAIL}")

    # Abstract
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "We build a Retrieval-Augmented Generation (RAG) assistant for questions about university regulations "
        "using a small corpus of official rulebook documents. We compare (i) a simple information retrieval system "
        "(BM25 over text chunks), (ii) a popular LLM baseline (ChatGPT without access to the corpus), and (iii) a RAG pipeline "
        "that retrieves relevant passages and uses them as context for answer generation. We also implement explicit no-answer detection "
        "based on retrieval confidence, improving robustness on out-of-corpus and unrelated queries."
    )

    # 1 Introduction
    doc.add_heading("1 Introduction", level=1)
    doc.add_paragraph(
        "Students often need quick, accurate answers about institutional rules (grading, appeals, scholarships, conduct, services). "
        "General-purpose LLMs can respond fluently but may hallucinate local policies. Retrieval-augmented generation mitigates this risk "
        "by grounding answers in official documents and by refusing to answer when the corpus does not contain the needed information."
    )

    # 2 Related Work
    doc.add_heading("2 Related Work", level=1)
    doc.add_paragraph(
        "RAG combines retrieval with generation to support knowledge-intensive question answering. "
        "Classic RAG approaches retrieve documents and condition a seq2seq model on them (Lewis et al., 2020). "
        "Recent work studies improving faithfulness and deciding when to retrieve or abstain (e.g., Self-RAG; Asai et al., 2023). "
        "For evaluation, RAG-specific metrics and pipelines (e.g., RAGAS; Es et al., 2023) highlight the importance of grounding and citation quality."
    )

    # 3 Data & Preprocessing
    doc.add_heading("3 Data and Preprocessing", level=1)
    doc.add_paragraph(
        "We collect official University of Bucharest documents (PDFs) and build a chunk-level dataset. "
        "Each PDF is parsed page-by-page, whitespace is normalized, pages are concatenated, and the text is chunked into overlapping segments "
        "(~1000 characters with overlap) with metadata (document id, page range, chunk id). The final dataset is stored as JSONL."
    )

    doc.add_paragraph("Dataset summary (chunks per document):")
    table = doc.add_table(rows=1, cols=2)
    hdr = table.rows[0].cells
    hdr[0].text = "doc_id"
    hdr[1].text = "#chunks"
    for doc_id, n in stats.items():
        row = table.add_row().cells
        row[0].text = doc_id
        row[1].text = str(n)

    # 4 Systems
    doc.add_heading("4 Systems", level=1)
    doc.add_paragraph("IRS baseline (BM25): index all chunks using BM25 and return top-k passages.")
    doc.add_paragraph(
        "LLM baseline (ChatGPT-only): ask the model the same questions without providing any rulebook text."
    )
    doc.add_paragraph(
        "RAG assistant: hybrid retrieval (BM25 candidate generation + embedding re-ranking) returns top-k passages; "
        "an answer is generated from those passages. We additionally implement no-answer detection: if the maximum cosine similarity "
        "is below a threshold, the system abstains ('not enough information in provided documents'), to avoid spurious references."
    )

    # 5 Evaluation
    doc.add_heading("5 Evaluation", level=1)
    doc.add_paragraph(
        "We follow the course rubric: 10 queries total: 7 answerable queries (A), 2 on-topic but missing from the corpus (B), and 1 unrelated (C). "
        "Scoring: (A) 1 point for a meaningful reference, 0.2 for mismatch, 0 for hallucination; (B) 1 point if identified as non-existent, 0.2 if anything is returned, 0 otherwise; "
        "(C) 1 point for identifying unrelated and not answering, 0.2 for answering without reference, 0 for returning any reference."
    )

    doc.add_paragraph("Query set:")
    qtable = doc.add_table(rows=1, cols=3)
    qhdr = qtable.rows[0].cells
    qhdr[0].text = "id"
    qhdr[1].text = "type"
    qhdr[2].text = "query"
    for q in questions:
        row = qtable.add_row().cells
        row[0].text = q.id
        row[1].text = q.type
        row[2].text = q.query

    # 6 Results (retrieval-only evidence + placeholders)
    doc.add_heading("6 Results", level=1)
    if rag_rows:
        counts = {"ok": 0, "no_answer": 0}
        for r in rag_rows:
            counts[r.get("status", "ok")] = counts.get(r.get("status", "ok"), 0) + 1
        doc.add_paragraph(
            f"RAG retrieval/no-answer behavior on the 10-query set: ok={counts.get('ok',0)}, no_answer={counts.get('no_answer',0)}. "
            "This is retrieval-stage evidence; final generation results depend on the LLM answers produced from retrieved context."
        )

        rtable = doc.add_table(rows=1, cols=4)
        rh = rtable.rows[0].cells
        rh[0].text = "id"
        rh[1].text = "type"
        rh[2].text = "status"
        rh[3].text = "max_score"
        for r in rag_rows:
            row = rtable.add_row().cells
            row[0].text = str(r.get("id"))
            row[1].text = str(r.get("type"))
            row[2].text = str(r.get("status"))
            row[3].text = f"{float(r.get('max_score',0.0)):.3f}"

        doc.add_paragraph(
            "To complete the full comparison, we store ChatGPT-only answers and RAG answers (context + ChatGPT) in results/ "
            "after running the interactive collection script."
        )
    else:
        doc.add_paragraph(
            "No retrieval log found yet. Generate it with: python eval/manual_run.py --generate-only"
        )

    # 7 Conclusion
    doc.add_heading("7 Conclusion", level=1)
    doc.add_paragraph(
        "We implemented a rulebook QA assistant with both BM25 and hybrid RAG retrieval, plus an explicit abstention mechanism. "
        "The dataset creation and retrieval components are fully reproducible from local PDFs. The remaining step is to run and score "
        "LLM-only and RAG generations over the fixed 10-query set to produce final rubric scores."
    )

    # References
    doc.add_heading("References", level=1)
    doc.add_paragraph("Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.")
    doc.add_paragraph("Asai, A. et al. (2023). Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.")
    doc.add_paragraph("Es, S. et al. (2023). RAGAS: Automated Evaluation of Retrieval Augmented Generation.")

    # Appendix
    doc.add_heading("Appendix A: Artifacts", level=1)
    doc.add_paragraph("Corpus documents (doc_id):")
    for doc_id in stats.keys():
        doc.add_paragraph(str(doc_id), style=None)

    if raw_dir.exists() and any(raw_dir.glob("*.pdf")):
        doc.add_paragraph("Raw PDFs are available locally under raw_data/ (not always included in minimal submission archives).")
    else:
        doc.add_paragraph("Raw PDFs are not included in this package; the prepared chunk/index files are under data/.")

    doc.add_paragraph("Queries: see eval/questions.json")
    doc.add_paragraph("Prompts: see results/prompts.txt")
    doc.add_paragraph("Retrieval logs: results/rag_context.jsonl and results/rag_retrieval.txt")

    doc.save(OUT_PAPER)


def add_bullets(slide, title: str, bullets: List[str]) -> None:
    slide.shapes.title.text = title
    body = slide.shapes.placeholders[1].text_frame
    body.clear()
    for i, b in enumerate(bullets):
        p = body.paragraphs[0] if i == 0 else body.add_paragraph()
        p.text = b
        p.level = 0


def build_slides() -> None:
    questions = load_questions()
    rag_rows = load_rag_context()
    stats = dataset_stats()

    prs = Presentation()

    # Title slide
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = PROJECT_TITLE
    subtitle = slide.placeholders[1]
    subtitle.text = f"IRTM Project (2025–2026)\n{AUTHOR_NAME}"

    # Task
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Task",
        [
            "Build a RAG assistant over university rulebook PDFs",
            "Compare vs a simple IR system (BM25) and a popular LLM (ChatGPT)",
            "Evaluate with 10 queries: 7 answerable, 2 missing, 1 unrelated",
        ],
    )

    # Data
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    bullets = [f"Documents: {len(stats)} PDFs (local corpus)", f"Total chunks: {sum(stats.values())}"]
    bullets += [f"- {k}: {v} chunks" for k, v in list(stats.items())[:5]]
    add_bullets(slide, "Dataset", bullets)

    # Preprocessing
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Preprocessing",
        [
            "PDF → page text extraction (pdfplumber)",
            "Whitespace normalization, remove empty lines",
            "Concatenate pages; chunk into overlapping segments",
            "Store JSONL: doc_id, pages, chunk_id, text",
        ],
    )

    # Baselines
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Baselines",
        [
            "IRS: BM25 over chunks (rank-bm25)",
            "LLM-only: ChatGPT without access to local PDFs",
        ],
    )

    # RAG retrieval
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "RAG Retrieval",
        [
            "Hybrid: BM25 generates candidates (top 20)",
            "Embeddings re-rank candidates by cosine similarity",
            "Return top-k passages with doc_id + page ranges",
        ],
    )

    # No-answer detection
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    bullets = [
        "Compute max cosine similarity over candidates",
        "If max_score < 0.50 → abstain (no_answer)",
        "Goal: avoid returning random references for missing/unrelated queries",
    ]
    if rag_rows:
        no_ans = [r for r in rag_rows if r.get("status") == "no_answer"]
        bullets.append(f"Observed no_answer on {len(no_ans)}/10 queries (after tuning)")
    add_bullets(slide, "No-Answer Handling", bullets)

    # Evaluation
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Evaluation (Rubric)",
        [
            "7 answerable queries: reward meaningful reference, penalize hallucination",
            "2 missing queries: reward correctly identifying absence",
            "1 unrelated query: reward refusing and not citing the dataset",
        ],
    )

    # Query list (short)
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Query Set (IDs)",
        [f"{q.id} ({q.type}): {q.query[:60]}..." for q in questions],
    )

    # Artifacts
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    add_bullets(
        slide,
        "Artifacts",
        [
            "results/prompts.txt (ChatGPT-only + RAG prompts)",
            "results/rag_retrieval.txt (retrieval-only evidence)",
            "results/scores.csv (fill 1/0.2/0 rubric scores)",
            "eval/manual_run.py (interactive collection of answers)",
        ],
    )

    prs.save(OUT_SLIDES)


def main() -> None:
    build_paper()
    build_slides()
    print("Wrote", OUT_PAPER, "and", OUT_SLIDES)


if __name__ == "__main__":
    main()
