import json
from pathlib import Path
from typing import List

# Simple BM25-based IRS over rulebook_chunks.jsonl
# Requires: pip install rank-bm25

from rank_bm25 import BM25Okapi  # type: ignore[import]

DATA_PATH = Path("data/rulebook_chunks.jsonl")


def load_chunks(path: Path = DATA_PATH):
    chunks: List[str] = []
    metas: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks.append(rec["text"])
            metas.append(rec)
    return chunks, metas


def tokenize(text: str) -> List[str]:
    # Very simple whitespace tokenizer; you can replace with a better one.
    return text.lower().split()


def build_bm25(chunks: List[str]) -> BM25Okapi:
    tokenized_corpus = [tokenize(doc) for doc in chunks]
    return BM25Okapi(tokenized_corpus)


def search(query: str, bm25: BM25Okapi, chunks: List[str], metas: List[dict], top_k: int = 5):
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)
    # Get top_k indices sorted by score descending
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    results = []
    for i in ranked_indices:
        results.append({
            "score": float(scores[i]),
            "text": chunks[i],
            "meta": metas[i],
        })
    return results


def interactive_cli():
    print("Loading chunks from", DATA_PATH)
    chunks, metas = load_chunks()
    print(f"Loaded {len(chunks)} chunks. Building BM25 index...")
    bm25 = build_bm25(chunks)
    print("Ready. Type a query (or 'quit' to exit).\n")

    while True:
        try:
            q = input("Query> ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        results = search(q, bm25, chunks, metas, top_k=5)
        for idx, r in enumerate(results, start=1):
            meta = r["meta"]
            print("-" * 80)
            print(f"Result {idx} | score={r['score']:.2f} | doc={meta['doc_id']} | pages={meta['page_start']}-{meta['page_end']}")
            print(r["text"][:800])  # truncate for display
        print("-" * 80)


if __name__ == "__main__":
    interactive_cli()
