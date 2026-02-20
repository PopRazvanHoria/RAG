import json
import textwrap
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np  # type: ignore[import]
from rank_bm25 import BM25Okapi  # type: ignore[import]
from sentence_transformers import SentenceTransformer  # type: ignore[import]


DATA_CHUNKS = Path("data/rulebook_chunks.jsonl")
EMB_PATH = Path("data/embeddings.npy")
META_PATH = Path("data/embeddings_meta.jsonl")
QUESTIONS_PATH = Path("eval/questions.json")

OUT_DIR = Path("results")
OUT_CHATGPT_ONLY = OUT_DIR / "chatgpt_only.txt"
OUT_RAG = OUT_DIR / "rag.txt"
OUT_RAG_CONTEXT = OUT_DIR / "rag_context.jsonl"
OUT_RAG_RETRIEVAL = OUT_DIR / "rag_retrieval.txt"
OUT_PROMPTS = OUT_DIR / "prompts.txt"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

TOP_K_FINAL = 5
BM25_CANDIDATES = 20
MIN_SIMILARITY = 0.50

END_SENTINEL = "<<<END>>>"  # paste this on a new line to finish pasting an answer


@dataclass
class Question:
    id: str
    type: str
    query: str


def load_questions() -> List[Question]:
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return [Question(**q) for q in data]


def load_chunks_and_meta() -> Tuple[List[str], List[dict]]:
    chunks: List[str] = []
    metas: List[dict] = []
    with DATA_CHUNKS.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks.append(rec["text"])
            metas.append(rec)
    return chunks, metas


def load_index_meta() -> List[dict]:
    metas: List[dict] = []
    with META_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return metas


def tokenize(text: str) -> List[str]:
    return text.lower().split()


def build_bm25(corpus: List[str]) -> BM25Okapi:
    return BM25Okapi([tokenize(doc) for doc in corpus])


def hybrid_retrieve(
    query: str,
    *,
    chunks: List[str],
    metas: List[dict],
    embeddings: np.ndarray,
    bm25: BM25Okapi,
    model: SentenceTransformer,
    top_k_final: int = TOP_K_FINAL,
    bm25_candidates: int = BM25_CANDIDATES,
    min_similarity: float = MIN_SIMILARITY,
) -> Dict[str, object]:
    tokenized_q = tokenize(query)
    bm25_scores = bm25.get_scores(tokenized_q)

    cand_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True,
    )[: min(bm25_candidates, len(bm25_scores))]

    q_emb = model.encode([query], convert_to_numpy=True)[0]
    q_norm = float(np.linalg.norm(q_emb)) or 1.0

    scored: List[Tuple[int, float]] = []
    max_score = -1.0
    for i in cand_indices:
        emb = embeddings[i]
        emb_norm = float(np.linalg.norm(emb)) or 1.0
        score = float(np.dot(emb, q_emb) / (emb_norm * q_norm))
        scored.append((i, score))
        max_score = max(max_score, score)

    scored.sort(key=lambda x: x[1], reverse=True)
    scored = scored[: min(top_k_final, len(scored))]

    if max_score < min_similarity:
        return {"status": "no_answer", "max_score": max_score, "results": []}

    results = []
    for idx, score in scored:
        m = metas[idx]
        results.append(
            {
                "score": float(score),
                "chunk_id": m.get("chunk_id"),
                "doc_id": m.get("doc_id"),
                "page_start": m.get("page_start"),
                "page_end": m.get("page_end"),
                "text": chunks[idx],
                "meta": m,
            }
        )
    return {"status": "ok", "max_score": max_score, "results": results}


def format_context(results: List[dict], max_chars_each: int = 1200) -> str:
    parts = []
    for i, r in enumerate(results, start=1):
        header = (
            f"[Fragment {i}] score={r['score']:.3f} | doc={r['doc_id']} | pages={r['page_start']}-{r['page_end']} | chunk={r['chunk_id']}"
        )
        text = r["text"].strip()
        if len(text) > max_chars_each:
            text = text[:max_chars_each].rstrip() + "..."
        parts.append(header + "\n" + text)
    return "\n\n".join(parts)


def read_multiline_answer() -> str:
    lines: List[str] = []
    while True:
        line = input()
        if line.strip() == END_SENTINEL:
            break
        lines.append(line)
    return "\n".join(lines).strip()


def write_header(f, title: str):
    f.write("=" * 80 + "\n")
    f.write(title + "\n")
    f.write("=" * 80 + "\n\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual evaluator for ChatGPT-only vs RAG (retrieval + ChatGPT).")
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Only generate results/prompts.txt (and exit). Does not ask for pasted answers.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_CHUNKS.exists():
        raise SystemExit("Missing data/rulebook_chunks.jsonl. Run prepare_dataset.py first.")
    if not EMB_PATH.exists() or not META_PATH.exists():
        raise SystemExit("Missing embeddings index. Run: python rag_index.py build")

    questions = load_questions()
    chunks, chunk_metas = load_chunks_and_meta()

    # Sanity check: meta file should align with chunk file order
    index_metas = load_index_meta()
    if len(index_metas) != len(chunk_metas):
        print(
            f"Warning: embeddings_meta length ({len(index_metas)}) != chunk metas length ({len(chunk_metas)}). "
            "Continuing, but alignment might be off."
        )

    embeddings = np.load(EMB_PATH)
    if embeddings.shape[0] != len(chunks):
        print(
            f"Warning: embeddings rows ({embeddings.shape[0]}) != chunks ({len(chunks)}). "
            "Continuing, but results may be wrong."
        )

    print(f"Loaded {len(chunks)} chunks. Building BM25 and loading embedding model...")
    bm25 = build_bm25(chunks)
    model = SentenceTransformer(MODEL_NAME)

    # 1) Generate prompts file (so you can reuse without running the interactive flow)
    with OUT_PROMPTS.open("w", encoding="utf-8") as f:
        write_header(f, "ChatGPT-only prompts")
        for q in questions:
            f.write(f"{q.id} ({q.type})\n")
            f.write(q.query + "\n\n")
        write_header(f, "RAG prompts (context + question)")
        for q in questions:
            retrieval = hybrid_retrieve(
                q.query,
                chunks=chunks,
                metas=chunk_metas,
                embeddings=embeddings,
                bm25=bm25,
                model=model,
            )
            f.write(f"{q.id} ({q.type})\n")
            if retrieval["status"] == "no_answer":
                f.write(f"[No-answer] max_score={retrieval['max_score']:.3f}\n")
                f.write("Question:\n" + q.query + "\n\n")
            else:
                ctx = format_context(retrieval["results"])  # type: ignore[arg-type]
                f.write("Context:\n" + ctx + "\n\n")
                f.write("Question:\n" + q.query + "\n\n")

    print(f"Wrote prompts to {OUT_PROMPTS}")

    # 2) Interactive collection for ChatGPT-only
    if args.generate_only:
        # Also write retrieval-only reports for convenience.
        with OUT_RAG_CONTEXT.open("w", encoding="utf-8") as ctx_out, OUT_RAG_RETRIEVAL.open(
            "w", encoding="utf-8"
        ) as txt_out:
            write_header(txt_out, "RAG retrieval-only report")
            txt_out.write(
                f"Settings: top_k={TOP_K_FINAL}, bm25_candidates={BM25_CANDIDATES}, min_similarity={MIN_SIMILARITY}\n\n"
            )
            for q in questions:
                retrieval = hybrid_retrieve(
                    q.query,
                    chunks=chunks,
                    metas=chunk_metas,
                    embeddings=embeddings,
                    bm25=bm25,
                    model=model,
                )
                record = {
                    "id": q.id,
                    "type": q.type,
                    "query": q.query,
                    "status": retrieval["status"],
                    "max_score": float(retrieval["max_score"]),
                    "results": retrieval["results"],
                }
                ctx_out.write(json.dumps(record, ensure_ascii=False) + "\n")

                txt_out.write(f"{q.id} ({q.type})\n{q.query}\n")
                txt_out.write(f"status={record['status']} max_score={record['max_score']:.3f}\n\n")
                if record["status"] == "ok":
                    txt_out.write(format_context(record["results"]))
                    txt_out.write("\n\n")
                else:
                    txt_out.write("(No sufficiently similar chunks found.)\n\n")

        print("Generate-only mode: wrote retrieval reports and skipping interactive answer collection.")
        return

    with OUT_CHATGPT_ONLY.open("w", encoding="utf-8") as out:
        write_header(out, "ChatGPT-only results")
        out.write(
            "Paste each ChatGPT answer, then on a new line paste the sentinel: "
            + END_SENTINEL
            + "\n\n"
        )

        for q in questions:
            print("\n" + "-" * 80)
            print(f"CHATGPT-ONLY {q.id} ({q.type})")
            print(q.query)
            print("Paste ChatGPT answer now. End with", END_SENTINEL)

            ans = read_multiline_answer()

            out.write(f"{q.id} ({q.type})\n")
            out.write(q.query + "\n\n")
            out.write(ans + "\n\n")

    print(f"Saved ChatGPT-only answers to {OUT_CHATGPT_ONLY}")

    # 3) Interactive collection for RAG (retrieval done automatically)
    with OUT_RAG.open("w", encoding="utf-8") as out, OUT_RAG_CONTEXT.open(
        "w", encoding="utf-8"
    ) as ctx_out:
        write_header(out, "RAG results (retrieval + ChatGPT answer)")
        out.write(
            "For each question, I will show the retrieved context. Paste that into ChatGPT together with the question, "
            "then paste ChatGPT's answer here. End with "
            + END_SENTINEL
            + "\n\n"
        )

        for q in questions:
            retrieval = hybrid_retrieve(
                q.query,
                chunks=chunks,
                metas=chunk_metas,
                embeddings=embeddings,
                bm25=bm25,
                model=model,
            )

            print("\n" + "-" * 80)
            print(f"RAG {q.id} ({q.type})")
            if retrieval["status"] == "no_answer":
                print(
                    f"No-answer detected (max_score={retrieval['max_score']:.3f}). "
                    "For this query, the correct behaviour is to say it is not covered by the provided documents."
                )
                prompt = f"Question:\n{q.query}\n\nAnswer:\n"
                context_for_log = {
                    "id": q.id,
                    "type": q.type,
                    "query": q.query,
                    "status": "no_answer",
                    "max_score": float(retrieval["max_score"]),
                    "results": [],
                }
            else:
                ctx = format_context(retrieval["results"])  # type: ignore[arg-type]
                print("Use this context + question in ChatGPT:\n")
                print(ctx)
                prompt = f"Context:\n{ctx}\n\nQuestion:\n{q.query}\n\nAnswer:\n"
                context_for_log = {
                    "id": q.id,
                    "type": q.type,
                    "query": q.query,
                    "status": "ok",
                    "max_score": float(retrieval["max_score"]),
                    "results": retrieval["results"],
                }

            # Save retrieval context
            ctx_out.write(json.dumps(context_for_log, ensure_ascii=False) + "\n")

            print("\nNow paste ChatGPT answer for the RAG prompt. End with", END_SENTINEL)
            ans = read_multiline_answer()

            out.write(f"{q.id} ({q.type})\n")
            out.write(q.query + "\n\n")
            out.write("PROMPT USED:\n" + prompt + "\n")
            out.write("ANSWER:\n" + ans + "\n\n")

    print(f"Saved RAG answers to {OUT_RAG}")
    print(f"Saved RAG retrieval context to {OUT_RAG_CONTEXT}")


if __name__ == "__main__":
    main()
