"""Turn (chunk id, question, answer) triples into the RAFT train/eval files.

Each example shows three fragments. Distractors are chunks the retriever considers similar to the
question. A share of the training examples has no gold fragment and is answered with a refusal, so
the model learns to decline. The eval questions are also saved without their gold chunk, to measure
whether it does.
"""
import re

from common import (EVAL_PATH, REFUSAL_ANSWER, TRAIN_PATH, UNANSWERABLE_PATH, write_jsonl)
from retriever import Retriever


def _words(text):
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) >= 4 or w.isdigit()}


def _may_contain(chunk, gold, answer):
    """True if the chunk is the gold one, overlaps it, or shares most of the answer's words."""
    if chunk["source"] == gold["source"] and abs(chunk["id"] - gold["id"]) <= 1:
        return True
    a = _words(answer)
    return bool(a) and len(a & _words(chunk["text"])) / len(a) >= 0.6


def write_dataset(pairs, chunks, rng, unanswerable, log):
    """Write train, eval and unanswerable-eval files. The first 10% of `pairs` become the eval set."""
    by_id = {c["id"]: c for c in chunks}
    n_eval = max(1, round(len(pairs) * 0.1))
    refuse = set(rng.sample(range(n_eval, len(pairs)), round((len(pairs) - n_eval) * unanswerable)))
    retriever = Retriever()

    rows, eval_unanswerable = [], []
    for i, (cid, question, answer) in enumerate(pairs):
        gold = by_id[cid]
        near = [c for c in retriever.search(question, 30) if not _may_contain(c, gold, answer)]
        if len(near) < 3:
            raise SystemExit("Not enough distractor chunks: add more or longer documents.")
        if i < n_eval:
            eval_unanswerable.append({"question": question, "gold_chunk_id": cid,
                                      "fragments": [c["text"] for c in near[:3]]})
        pool = near[:15]
        if i in refuse:
            frags, target = rng.sample(pool, 3), REFUSAL_ANSWER
        else:
            frags, target = [gold] + rng.sample(pool, 2), answer
            rng.shuffle(frags)
        rows.append({
            "question": question,
            "answer": target,
            "fragments": [f["text"] for f in frags],  # displayed as Fragmento 1..3
            "gold_index": next((j for j, f in enumerate(frags) if f["id"] == cid), -1),  # -1: absent
            "gold_chunk_id": cid,
            "source": gold["source"],
            "page": gold["page"],
        })

    write_jsonl(EVAL_PATH, rows[:n_eval])
    write_jsonl(TRAIN_PATH, rows[n_eval:])
    write_jsonl(UNANSWERABLE_PATH, eval_unanswerable)
    log.info("train=%d (%d sin respuesta) -> %s | eval=%d -> %s | eval sin respuesta=%d -> %s",
             len(rows) - n_eval, len(refuse), TRAIN_PATH.name, n_eval, EVAL_PATH.name,
             len(eval_unanswerable), UNANSWERABLE_PATH.name)
