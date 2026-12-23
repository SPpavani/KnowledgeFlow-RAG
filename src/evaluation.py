"""Retrieval + refusal metrics for a labelled question set."""
from __future__ import annotations

import json
from pathlib import Path

from src.query.rag import KnowledgeFlow


def load_questions(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evaluate(kf: KnowledgeFlow, questions: list[dict]) -> dict:
    answerable = [q for q in questions if q["expected_source"]]
    out_of_scope = [q for q in questions if not q["expected_source"]]
    rows = []
    for q in questions:
        hits = kf.retrieve(q["question"])
        ans = kf.ask(q["question"])
        rows.append((q, hits, ans))

    def rate(n, d):
        return round(n / d, 3) if d else 0.0

    src1 = fact1 = fact3 = src3 = wrong_refusal = 0
    problems = []
    sims_ok, sims_oos = [], []
    for q, hits, ans in rows:
        if q["expected_source"]:
            sims_ok.append(ans.top_similarity)
            fact = q["expected_fact"].lower()
            s1 = bool(hits) and hits[0][0].metadata["source"] == q["expected_source"]
            s3 = any(d.metadata["source"] == q["expected_source"] for d, _ in hits)
            f1 = bool(hits) and fact in hits[0][0].page_content.lower()
            f3 = any(fact in d.page_content.lower() for d, _ in hits)
            src1 += s1; src3 += s3; fact1 += f1; fact3 += f3; wrong_refusal += ans.refused
            if not f1 or ans.refused:
                problems.append({"id": q["id"], "question": q["question"], "refused": ans.refused,
                                 "fact_in_top1": f1, "fact_in_top3": f3, "top_similarity": ans.top_similarity})
        else:
            sims_oos.append(ans.top_similarity)
            if not ans.refused:
                problems.append({"id": q["id"], "question": q["question"], "refused": False,
                                 "answered_out_of_scope": True, "top_similarity": ans.top_similarity})
    return {
        "questions": len(questions), "answerable": len(answerable), "out_of_scope": len(out_of_scope),
        "source_hit_at_1": rate(src1, len(answerable)), "source_hit_at_3": rate(src3, len(answerable)),
        "fact_in_top1": rate(fact1, len(answerable)), "fact_in_top3": rate(fact3, len(answerable)),
        "wrongly_refused_rate": rate(wrong_refusal, len(answerable)),
        "correct_refusal_rate": rate(sum(a.refused for q, _, a in rows if not q["expected_source"]), len(out_of_scope)),
        "similarity_answerable_min": min(sims_ok, default=0.0), "similarity_out_of_scope_max": max(sims_oos, default=0.0),
        "problems": problems,
    }
