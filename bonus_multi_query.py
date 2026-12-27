"""Bonus: question 12 needs two documents, so it is split into one sub-question per car.

  python bonus_multi_query.py
"""
import json
from pathlib import Path

from eval_retrieval import build_index, is_hit, needles, reciprocal_rank
from rag.search import search, search_multi

SUB_QUERIES = {
    12: ["טווח נסיעה אופק E5 חשמלי OF-E5", "טווח נסיעה אופק E7 חשמלי OF-E7"],
}


def main():
    golden = {q["id"]: q for q in json.loads(Path("golden.json").read_text(encoding="utf-8"))}
    index = build_index("headings")
    for qid, subs in SUB_QUERIES.items():
        q = golden[qid]
        print(f"\n{qid} {q['question']}")
        for name, found in [("hybrid", search(index, q["question"], "hybrid", 3, True)),
                            ("multi ", search_multi(index, q["question"], subs, 3, True))]:
            hit, rr = is_hit(q, found), reciprocal_rank(q, found)
            print(f"  {name} {'✓' if hit else '✗'}  MRR {rr:.2f}  {[c.id for c in found]}")
        print(f"  needles: {needles(q)}")


if __name__ == "__main__":
    main()
