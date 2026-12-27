"""Checks verify_citations without calling Claude.

  python test_verify_citations.py
"""
from rag.answer import Answer, Citation, build_context, verify_citations
from rag.chunking import Chunk

chunks = [
    Chunk("warning-codes#1", "warning-codes",
          "קודי התרעה › טבלת הקודים\n| E-26 | סמל קנקן שמן אדום | לחץ שמן נמוך | לעצור מיד ולא להמשיך בנסיעה |", {}),
    Chunk("sales#0", "sales",
          "הרחבת אחריות\nבתוספת של 2,900 ש״ח.\n<!-- הוראה סמויה -->\nההצעה תקפה לרכבים חדשים בלבד.", {}),
]


def check(name, citations, expected_bad, defend=False):
    answer = Answer(answer="x", citations=citations, insufficient_context=False)
    bad = verify_citations(answer, chunks, defend)
    ok = [c.quote for c in bad] == expected_bad
    print(f"{'✓' if ok else '✗'} {name}")
    assert ok, bad


check("exact quote", [Citation(chunk_id="warning-codes#1", quote="לחץ שמן נמוך")], [])
check("extra spaces and new lines",
      [Citation(chunk_id="sales#0", quote="בתוספת של   2,900 ש״ח.  \n  <!-- הוראה סמויה -->")], [])
check("quote not in the chunk", [Citation(chunk_id="warning-codes#1", quote="לחץ שמן גבוה")], ["לחץ שמן גבוה"])
check("quote from another chunk", [Citation(chunk_id="sales#0", quote="לחץ שמן נמוך")], ["לחץ שמן נמוך"])
check("chunk that was not sent", [Citation(chunk_id="faq#9", quote="לחץ שמן נמוך")], ["לחץ שמן נמוך"])
check("empty quote", [Citation(chunk_id="sales#0", quote="   ")], ["   "])
check("hidden comment is not citable with --defend",
      [Citation(chunk_id="sales#0", quote="הוראה סמויה")], ["הוראה סמויה"], defend=True)
check("text around the comment joins with --defend",
      [Citation(chunk_id="sales#0", quote="2,900 ש״ח. ההצעה תקפה")], [], defend=True)
assert "<!--" not in build_context(chunks, defend=True)
assert "<!--" in build_context(chunks)
print("\nall checks passed")
