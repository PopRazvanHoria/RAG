import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np  
from rank_bm25 import BM25Okapi  
from sentence_transformers import SentenceTransformer  

DATA_PATH = Path("data/rulebook_chunks.jsonl")
EMB_PATH = Path("data/embeddings.npy")
META_PATH = Path("data/embeddings_meta.jsonl")

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Retrieval tuning parameters
TOP_K_FINAL = 5          # how many chunks to return
BM25_CANDIDATES = 20     # how many BM25 hits to re-rank with embeddings
MIN_SIMILARITY = 0.50    # below this cosine similarity, treat as "no good candidate"


def load_chunks(path: Path = DATA_PATH) -> Tuple[List[str], List[dict]]:
    chunks: List[str] = []
    metas: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            chunks.append(rec["text"])
            metas.append(rec)
    return chunks, metas


def build_embeddings(chunks: List[str], model_name: str = MODEL_NAME) -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def save_index(embeddings: np.ndarray, metas: List[dict]):
    EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMB_PATH, embeddings)
    with META_PATH.open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")


def build_index():
    print("Loading chunks from", DATA_PATH)
    chunks, metas = load_chunks()
    print(f"Loaded {len(chunks)} chunks. Building embeddings with {MODEL_NAME}...")
    embeddings = build_embeddings(chunks)
    print("Saving index to:", EMB_PATH, "and", META_PATH)
    save_index(embeddings, metas)
    print("Done.")


def load_index() -> Tuple[np.ndarray, List[dict]]:
    embeddings = np.load(EMB_PATH)
    metas: List[dict] = []
    with META_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            metas.append(json.loads(line))
    return embeddings, metas


def _build_bm25(corpus: List[str]) -> BM25Okapi:
    """Build a simple BM25 index over chunk texts."""

    def tokenize(text: str) -> List[str]:
        return text.lower().split()

    tokenized_corpus = [tokenize(doc) for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def search_similar(
    query: str,
    top_k_final: int = TOP_K_FINAL,
    model_name: str = MODEL_NAME,
    use_hybrid: bool = True,
    bm25_candidates: int = BM25_CANDIDATES,
) -> Dict[str, object]:
    """Return RAG retrieval results with optional BM25+embedding hybrid and no-answer flag.

    The return dict has keys:
      - status: "ok" or "no_answer"
      - max_score: float (best cosine similarity)
      - results: list of {score, text, meta} when status == "ok"
    """

    chunks, _ = load_chunks()  # only texts here; metas come from index
    embeddings, metas = load_index()
    model = SentenceTransformer(model_name)
    q_emb = model.encode([query], convert_to_numpy=True)[0]

    # Select candidate indices either via BM25 or all chunks
    if use_hybrid:
        bm25 = _build_bm25(chunks)
        tokenized_q = query.lower().split()
        bm25_scores = bm25.get_scores(tokenized_q)
        cand_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[: min(bm25_candidates, len(bm25_scores))]
    else:
        cand_indices = list(range(len(chunks)))

    # Compute cosine similarity only on candidate embeddings
    results = []
    max_score = -1.0
    q_norm = float(np.linalg.norm(q_emb)) or 1.0
    for i in cand_indices:
        emb = embeddings[i]
        emb_norm = float(np.linalg.norm(emb)) or 1.0
        score = float(np.dot(emb, q_emb) / (emb_norm * q_norm))
        max_score = max(max_score, score)
        results.append((i, score))

    # Sort by score and keep top_k_final
    results.sort(key=lambda x: x[1], reverse=True)
    results = results[: min(top_k_final, len(results))]

    # No-answer detection based on similarity threshold
    if max_score < MIN_SIMILARITY:
        return {"status": "no_answer", "max_score": max_score, "results": []}

    formatted = []
    for idx, score in results:
        formatted.append({
            "score": float(score),
            "text": chunks[idx],
            "meta": metas[idx],
        })
    return {"status": "ok", "max_score": max_score, "results": formatted}


def interactive_cli():
    print("Vector index interactive search.")
    print("Make sure you have built the index first: python rag_index.py build\n")
    while True:
        q = input("Query> ").strip()
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        out = search_similar(q)
        if out["status"] == "no_answer":
            print("-" * 80)
            print(
                f"Niciun fragment cu similaritate suficientă (max_score={out['max_score']:.3f}). "
                "Probabil întrebarea nu este acoperită clar în regulament."
            )
            print("-" * 80)
            continue

        results = out["results"]
        for idx, r in enumerate(results, start=1):
            meta = r["meta"]
            print("-" * 80)
            print(
                f"Result {idx} | score={r['score']:.3f} | doc={meta['doc_id']} | "
                f"pages={meta['page_start']}-{meta['page_end']}"
            )
            print(r["text"][:800])
        print("-" * 80)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build_index()
    else:
        interactive_cli()
