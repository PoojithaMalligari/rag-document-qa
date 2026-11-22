"""Step 4: measure accuracy.  Run: python evaluate.py
For each question we check:
  - retrieval hit : expected_source file appears in the retrieved chunks
  - answer correct: ALL expected_keywords appear in the answer (simple check)
Try different TOP_K / CHUNK_SIZE in config.py (re-run ingest.py after changing chunk size)
and record the results table in the README.
"""
import json
import time
from rag import answer
import config

tests = json.load(open("test_questions.json", encoding="utf-8"))
hits = correct = 0
for t in tests:
    reply, _, metas = answer(t["question"])
    hit = any(m["source"] == t["expected_source"] for m in metas)
    ok = all(k.lower() in reply.lower() for k in t["expected_keywords"])
    hits += hit
    correct += ok
    print(f"retrieval={'Y' if hit else 'N'} answer={'Y' if ok else 'N'} | {t['question'][:70]}")
    time.sleep(1)   # be gentle with free API rate limits

n = len(tests)
print(f"\nCONFIG chunk={config.CHUNK_SIZE} k={config.TOP_K}")
print(f"Retrieval accuracy: {hits}/{n}")
print(f"Answer accuracy   : {correct}/{n}")
