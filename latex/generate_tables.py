import json
from pathlib import Path
from typing import Dict, List, Tuple

DATA_DIR = Path("..") / "data"
RESULTS_DIR = Path("..") / "results"
EVAL_DIR = Path("..") / "eval"

CHUNKS_PATH = DATA_DIR / "rulebook_chunks.jsonl"
RAG_CONTEXT_PATH = RESULTS_DIR / "rag_context.jsonl"
QUESTIONS_PATH = EVAL_DIR / "questions.json"

OUT_TEX = Path("generated_tables.tex")


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
        .replace("^", "\\textasciicircum{}")
    )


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


def load_questions() -> List[dict]:
    if not QUESTIONS_PATH.exists():
        return []
    with QUESTIONS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_rag_context() -> List[dict]:
    if not RAG_CONTEXT_PATH.exists():
        return []
    rows: List[dict] = []
    with RAG_CONTEXT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def rag_counts(rows: List[dict]) -> Tuple[int, int]:
    ok = 0
    no_answer = 0
    for r in rows:
        status = r.get("status", "ok")
        if status == "no_answer":
            no_answer += 1
        else:
            ok += 1
    return ok, no_answer


def main() -> None:
    stats = dataset_stats()
    questions = load_questions()
    rag_rows = load_rag_context()
    ok, no_ans = rag_counts(rag_rows)

    parts: List[str] = []
    parts.append("% Auto-generated. Do not edit by hand.\n")

    # Dataset table
    parts.append("\\subsection*{Dataset summary (chunks per document)}\n")
    if stats:
        parts.append("\\begin{tabular}{l r}\n")
        parts.append("\\toprule\n")
        parts.append("doc\\_id & \\#chunks \\\\\n")
        parts.append("\\midrule\n")
        for doc_id, n in stats.items():
            parts.append(f"{latex_escape(doc_id)} & {n} \\\\\n")
        parts.append("\\bottomrule\n")
        parts.append("\\end{tabular}\n")
        parts.append("\\\n")
        parts.append(f"\\\nTotal chunks: {sum(stats.values())}. Documents: {len(stats)}.\n")
    else:
        parts.append("No dataset found at data/rulebook\\_chunks.jsonl.\\\\\n")

    # Query set table
    parts.append("\\subsection*{Query set}\n")
    if questions:
        parts.append("\\begin{tabular}{l l p{0.7\\linewidth}}\n")
        parts.append("\\toprule\n")
        parts.append("id & type & query \\\\\n")
        parts.append("\\midrule\n")
        for q in questions:
            parts.append(
                f"{latex_escape(str(q.get('id','')))} & {latex_escape(str(q.get('type','')))} & {latex_escape(str(q.get('query','')))} \\\\\n"
            )
        parts.append("\\bottomrule\n")
        parts.append("\\end{tabular}\n")
        parts.append("\\\n")
    else:
        parts.append("No questions found at eval/questions.json.\\\\\n")

    # Retrieval log table
    parts.append("\\subsection*{RAG retrieval log (retrieval stage)}\n")
    if rag_rows:
        parts.append(
            f"Observed retrieval statuses on the 10-query set: ok={ok}, no\\_answer={no_ans}.\\\\\n"
        )
        parts.append("\\begin{tabular}{l l l r}\n")
        parts.append("\\toprule\n")
        parts.append("id & type & status & max\\_score \\\\\n")
        parts.append("\\midrule\n")
        for r in rag_rows:
            qid = str(r.get("id", ""))
            qtype = str(r.get("type", ""))
            status = str(r.get("status", ""))
            max_score = float(r.get("max_score", 0.0) or 0.0)
            parts.append(
                f"{latex_escape(qid)} & {latex_escape(qtype)} & {latex_escape(status)} & {max_score:.3f} \\\\\n"
            )
        parts.append("\\bottomrule\n")
        parts.append("\\end{tabular}\n")
        parts.append("\\\n")
    else:
        parts.append("No retrieval log found at results/rag\\_context.jsonl.\\\\\n")

    OUT_TEX.write_text("".join(parts), encoding="utf-8")
    print("Wrote", OUT_TEX)


if __name__ == "__main__":
    main()
