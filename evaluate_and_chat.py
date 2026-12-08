"""Step 4: evaluate Base-RAG vs RAFT-RAG and chat with the fine-tuned model.

Usage:
    python evaluate_and_chat.py --eval [--top-k 3] [--max-eval N] [--adapter DIR] [--out FILE]
    python evaluate_and_chat.py --chat
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from common import (ADAPTER_DIR, EVAL_OUT, EVAL_PATH, SYSTEM_PROMPT, UNANSWERABLE_PATH, build_user_message,
                    chatml, load_4bit_llm, load_tokenizer, mem_report, read_jsonl, setup_logging)
from retriever import Retriever


class Generator:
    def __init__(self, with_adapter=True, adapter_dir=ADAPTER_DIR):
        import torch
        self.torch = torch
        self.tok = load_tokenizer()
        model = load_4bit_llm()
        if with_adapter:
            from peft import PeftModel
            if not Path(adapter_dir).exists():
                raise SystemExit(f"No existe el adaptador {adapter_dir}. Ejecuta antes train_qlora.py")
            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self.model = model.eval()
        self.peft = with_adapter

    def answer(self, fragments, question, use_adapter=True, max_new_tokens=200):
        prompt = chatml(SYSTEM_PROMPT, build_user_message(fragments, question))
        inputs = self.tok(prompt, return_tensors="pt").to("cuda")
        kw = dict(max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05,
                  pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.convert_tokens_to_ids("<|im_end|>"))
        with self.torch.no_grad():
            if self.peft and not use_adapter:
                with self.model.disable_adapter():
                    out = self.model.generate(**inputs, **kw)
            else:
                out = self.model.generate(**inputs, **kw)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def tokens(s):
    return re.findall(r"\w+", s.lower())


def f1(pred, ref):
    p, r = Counter(tokens(pred)), Counter(tokens(ref))
    overlap = sum((p & r).values())
    if not overlap:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * prec * rec / (prec + rec)


REFUSAL_RE = re.compile(
    r"no (hay|existe|se dispone de|tengo) (la |suficiente )?información|información (es )?insuficiente|"
    r"no (se )?(proporciona|menciona|contiene|especifica|incluye)n? (la )?(información|respuesta)", re.I)


def is_refusal(answer):
    return bool(REFUSAL_RE.search(answer))


def run_eval(args, log):
    rows = read_jsonl(EVAL_PATH)[: args.max_eval]
    retr, gen = Retriever(), Generator(with_adapter=True, adapter_dir=args.adapter)
    mem_report(log, "after-load")
    results, base_f1, raft_f1, hits = [], [], [], 0
    for n, r in enumerate(rows, 1):
        hit = retr.search(r["question"], args.top_k)  # real retrieval, not the oracle context
        frags = [h["text"] for h in hit]
        base = gen.answer(frags, r["question"], use_adapter=False)
        raft = gen.answer(frags, r["question"], use_adapter=True)
        got_gold = any(h["id"] == r["gold_chunk_id"] for h in hit)
        hits += got_gold
        bf, rf = f1(base, r["answer"]), f1(raft, r["answer"])
        base_f1.append(bf)
        raft_f1.append(rf)
        results.append({
            "question": r["question"], "reference_answer": r["answer"],
            "retrieved": [{"source": h["source"], "page": h["page"], "score": h["score"]} for h in hit],
            "gold_retrieved": got_gold,
            "base_rag_answer": base, "raft_rag_answer": raft,
            "base_f1": round(bf, 3), "raft_f1": round(rf, 3),
        })
        log.info("[%d/%d] F1 base=%.2f raft=%.2f gold@%d=%s", n, len(rows), bf, rf, args.top_k, got_gold)
    mean = lambda x: round(sum(x) / len(x), 4) if x else 0.0
    out = {"n": len(rows), "summary": {"base_rag_mean_f1": mean(base_f1), "raft_rag_mean_f1": mean(raft_f1),
                                       f"retrieval_hit@{args.top_k}": mean([float(x["gold_retrieved"]) for x in results])},
           "results": results}
    for m in ("base", "raft"):  # refusing is only wrong if the gold chunk was actually retrieved
        for found, name in ((True, "wrong_refusals_gold_found"), (False, "refusals_gold_missed")):
            out["summary"][f"{m}_{name}"] = sum(
                is_refusal(x[f"{m}_rag_answer"]) for x in results if x["gold_retrieved"] == found)
    if UNANSWERABLE_PATH.exists():  # answer deliberately absent: the right reply is to decline
        missing = []
        for r in read_jsonl(UNANSWERABLE_PATH)[: args.max_eval]:
            base = gen.answer(r["fragments"], r["question"], use_adapter=False)
            raft = gen.answer(r["fragments"], r["question"], use_adapter=True)
            missing.append({"question": r["question"], "base_rag_answer": base, "raft_rag_answer": raft})
        out["summary"]["unanswerable_n"] = len(missing)
        out["summary"]["base_correct_refusals"] = sum(is_refusal(x["base_rag_answer"]) for x in missing)
        out["summary"]["raft_correct_refusals"] = sum(is_refusal(x["raft_rag_answer"]) for x in missing)
        out["unanswerable_results"] = missing
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("Resumen: %s -> %s", out["summary"], args.out)
    mem_report(log, "eval")


def run_chat(args, log):
    retr, gen = Retriever(), Generator(with_adapter=True, adapter_dir=args.adapter)
    print("\nChat RAFT en español. Escribe tu pregunta ('salir' para terminar).\n")
    while True:
        try:
            q = input("Tú> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"salir", "exit", "quit"}:
            break
        if not q:
            continue
        hits = retr.search(q, args.top_k)
        print("\nFragmentos recuperados:")
        for i, h in enumerate(hits, 1):
            preview = h["text"].replace("\n", " ")
            print(f"  [{i}] {h['source']} (pág. {h['page']}) score={h['score']:.3f}\n      {preview[:200]}...")
        print("\nRespuesta:", gen.answer([h["text"] for h in hits], q), "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--max-eval", type=int, default=1000)
    ap.add_argument("--adapter", default=str(ADAPTER_DIR))
    ap.add_argument("--out", default=str(EVAL_OUT))
    args = ap.parse_args()
    if not (args.eval or args.chat):
        ap.error("elige --eval y/o --chat")
    log = setup_logging()
    if args.eval:
        run_eval(args, log)
    if args.chat:
        run_chat(args, log)


if __name__ == "__main__":
    main()
