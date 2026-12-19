"""Step 6: collect real application responses and optionally run RAGAS judges.

Usage from project root:
    python scripts/evaluate.py --ingest-samples
    python scripts/evaluate.py --ingest-samples --judge

The first command measures only observed application behavior; the second uses
a paid OpenAI evaluation model unless a compatible judge is explicitly set up.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def load_dataset():
    path = ROOT / "sample_data" / "evaluation.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def collect(base_url: str, ingest_samples: bool, top_k: int):
    headers = {}
    if os.getenv("API_KEY"):
        headers["X-API-Key"] = os.environ["API_KEY"]
    rows = []
    # Local services must not be routed through a machine-wide network proxy.
    local = urlparse(base_url).hostname in {"localhost", "127.0.0.1", "::1"}
    with httpx.Client(base_url=base_url, headers=headers, timeout=120, trust_env=not local) as client:
        if ingest_samples:
            for path in sorted((ROOT / "sample_data").glob("*.md")):
                result = client.post("/v1/documents", files={"file": (path.name, path.read_bytes())})
                result.raise_for_status()
                print("Indexed:", path.name, result.json()["chunks_indexed"], "chunks")
        for example in load_dataset():
            result = client.post("/v1/query", json={"question": example["question"], "top_k": top_k})
            result.raise_for_status()
            answer = result.json()
            citation_files = {source["filename"] for source in answer["sources"]}
            returned_answer = answer["status"] == "answered"
            rows.append({
                **example,
                **answer,
                "expected_status_matched": returned_answer == example["answerable"],
                "expected_source_cited": (
                    example["expected_source"] in citation_files if example["answerable"] else None
                ),
            })
            print(f"{answer['status']:20s}  {answer['latency_ms']:9.2f} ms  {example['question']}")
    return rows


def score_with_ragas(rows):
    # Lazy imports: the API and unjudged evaluation do not require RAGAS.
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.embeddings.base import embedding_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    api_key = os.getenv("RAGAS_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set OPENAI_API_KEY or RAGAS_OPENAI_API_KEY for the RAGAS judge.")

    with OpenAI(api_key=api_key, timeout=90.0, max_retries=2) as client:
        llm = llm_factory(os.getenv("RAGAS_JUDGE_MODEL", "gpt-4o-mini"), client=client)
        embeddings = embedding_factory("openai", model="text-embedding-3-small", client=client)
        faithfulness = Faithfulness(llm=llm)
        relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)
        precision = ContextPrecision(llm=llm)
        recall = ContextRecall(llm=llm)

        for row in rows:
            scores = {key: None for key in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}
            # Unanswerable examples are assessed by abstention behavior rather than
            # forcing a ground-truth score on intentionally unavailable information.
            if row["answerable"]:
                q, a, contexts, reference = row["question"], row["answer"], row["retrieved_contexts"], row["reference"]
                if contexts:
                    scores["context_precision"] = float(precision.score(
                        user_input=q, reference=reference, retrieved_contexts=contexts
                    ).value)
                    scores["context_recall"] = float(recall.score(
                        user_input=q, reference=reference, retrieved_contexts=contexts
                    ).value)
                    if row["status"] == "answered":
                        scores["faithfulness"] = float(faithfulness.score(
                            user_input=q, response=a, retrieved_contexts=contexts
                        ).value)
                        scores["answer_relevancy"] = float(relevancy.score(
                            user_input=q, response=a
                        ).value)
                # If no context was retrieved for an answerable question, retrieval recall is zero.
                else:
                    scores["context_recall"] = 0.0
            row["ragas"] = {
                key: value if value is None or math.isfinite(value) else None for key, value in scores.items()
            }


def summary(rows):
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    report = {
        "questions": len(rows),
        "mean_latency_ms": round(mean(row["latency_ms"] for row in rows), 2),
        "answerable_response_rate": mean(row["status"] == "answered" for row in answerable),
        "unanswerable_abstention_rate": mean(row["status"] == "insufficient_context" for row in unanswerable),
        "expected_source_citation_rate": mean(row["expected_source_cited"] for row in answerable),
    }
    if "ragas" in rows[0]:
        for metric in rows[0]["ragas"]:
            valid = [row["ragas"][metric] for row in rows if row["ragas"][metric] is not None]
            report[metric] = {"mean": round(mean(valid), 4) if valid else None, "scored_questions": len(valid)}
    return report


def main():
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--ingest-samples", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--top-k", type=int, default=4, choices=range(1, 11))
    parser.add_argument("--out", type=Path, default=ROOT / "evaluation_results" / "report.json")
    args = parser.parse_args()
    rows = collect(args.base_url, args.ingest_samples, args.top_k)
    if args.judge:
        score_with_ragas(rows)
    report = {"summary": summary(rows), "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
