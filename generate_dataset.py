"""Step 2: let Qwen write Spanish questions and answers from the chunks, then build the RAFT dataset.

Usage:
    python generate_dataset.py [--max-samples 500] [--unanswerable 0.2] [--seed 42] [--overwrite]
"""
import argparse
import json
import random
import re
from collections import Counter

from common import (CHUNKS_PATH, PDF_DIR, TRAIN_PATH, chatml, free_memory, load_4bit_llm, load_tokenizer,
                    mem_report, setup_logging)
from raft_data import write_dataset

GEN_SYSTEM = "Eres un experto que crea preguntas y respuestas en español a partir de un texto."
GEN_USER = (
    "Lee el texto y crea UNA pregunta en español y su respuesta correcta y breve (1-3 frases), "
    "basada solo en el texto.\n\n"
    "La pregunta debe entenderse por sí sola, porque quien la lea NO verá el texto:\n"
    "- Nombra el tema concreto (la organización, el programa, la tecnología, el país, el año...).\n"
    "- No escribas 'según el texto', 'el documento', 'mencionado', 'este' ni 'dicho'.\n"
    "- No uses referencias vagas como 'el modelo', 'el régimen' o 'la empresa' sin decir cuál.\n"
    "{title}Texto:\n{chunk}\n\n"
    "Responde exactamente con este formato:\nPregunta: <pregunta>\nRespuesta: <respuesta>"
)
QA_RE = re.compile(r"Pregunta:\s*(.+?)\s*\n+\s*Respuesta:\s*(.+)", re.S | re.I)

# Wording that only makes sense if the reader can see the source text.
VAGUE_RE = re.compile(
    r"\b(texto|fragmento|pasaje|párrafo|mencionad\w*|menciona|anterior(es|mente)?|siguientes?|citad\w*|"
    r"proporcionad\w*|descrit[oa]s?|señalad\w*|dich[oa]s?|este|esta|estos|estas|ese|esa|esos|esas|"
    r"aquel\w*)\b|según (el|la) (documento|autor\w*)|(el|del|en el) documento\b",
    re.I,
)


# "la estrategia", "la segunda iniciativa"... without saying which one (case-sensitive on purpose:
# "el programa Horizonte" or "la estrategia de ..." are specific enough).
UNNAMED_RE = re.compile(
    r"\b(?:[Ll]as?|[Ee]l|[Ll]os)\s+(?:(?:primer|segund|tercer|cuart)\w*\s+)?"
    r"(?:estrategia|iniciativa|colaboración|estudio|plan|programa|modelo|medida|acción|empresa|centro)s?\b"
    r"(?!\s+(?:de|del|en|sobre|para|nacional|\"|“|[A-ZÁÉÍÓÚ]))"
)


def is_self_contained(question, min_words=8):
    """Reject questions that are too short to name their subject or that point at unseen text."""
    return (len(question.split()) >= min_words and not VAGUE_RE.search(question)
            and not UNNAMED_RE.search(question))


def parse_qa(text):
    """Return (question, answer, None) or (None, None, reason)."""
    m = QA_RE.search(text.replace("*", "").strip())  # the model often bolds the labels
    if not m:
        return None, None, "formato"
    q, a = m.group(1).strip(), m.group(2).strip()
    if len(a) < 5 or not q.endswith("?"):
        return None, None, "formato"
    if not is_self_contained(q):
        return None, None, "pregunta vaga"
    return q, a, None


def document_titles(chunks):
    """Title hint per PDF: its metadata title, else a descriptive file name, else nothing."""
    import pymupdf
    titles = {}
    for source in {c["source"] for c in chunks}:
        title = ""
        if (PDF_DIR / source).exists():
            with pymupdf.open(PDF_DIR / source) as doc:
                title = (doc.metadata.get("title") or "").strip()
        if not title:
            stem = source.rsplit(".", 1)[0].replace("_", " ")
            title = stem if len(stem.split()) >= 2 else ""
        titles[source] = f"Documento de origen: {title}\n" if title else ""
    return titles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-samples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unanswerable", type=float, default=0.2,
                    help="share of training examples without the gold chunk, answered with a refusal")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing dataset")
    ap.add_argument("--min-chunk-chars", type=int, default=120)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--passes", type=int, default=3, help="retries over chunks that were rejected")
    args = ap.parse_args()
    log = setup_logging()
    if TRAIN_PATH.exists() and not args.overwrite:
        raise SystemExit(f"{TRAIN_PATH} already exists. Use --overwrite to replace it.")
    rng = random.Random(args.seed)

    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    if len(chunks) < 3:
        raise SystemExit("Se necesitan al menos 3 fragmentos para construir ejemplos RAFT.")
    candidates = [c for c in chunks if len(c["text"]) >= args.min_chunk_chars]
    rng.shuffle(candidates)
    log.info("%d fragmentos totales, %d candidatos (objetivo: %d muestras)", len(chunks),
             len(candidates), args.max_samples)

    import torch
    tok = load_tokenizer()
    model = load_4bit_llm().eval()
    log.info("Modelo cargado en GPU")
    mem_report(log, "after-load")

    pairs, tried, rejected = [], 0, Counter()
    titles = document_titles(chunks)
    used, seen_questions = set(), set()
    for gold in candidates * args.passes:  # rejected chunks are retried; one sample per chunk
        if len(pairs) >= args.max_samples:
            break
        if gold["id"] in used:
            continue
        tried += 1
        prompt = chatml(GEN_SYSTEM, GEN_USER.format(chunk=gold["text"], title=titles[gold["source"]]))
        inputs = tok(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=0.4, top_p=0.9, pad_token_id=tok.pad_token_id)
        text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        question, answer, reason = parse_qa(text)
        if not reason and question.lower() in seen_questions:
            reason = "pregunta repetida"
        if reason:
            rejected[reason] += 1
            log.info("intento %d: descartada (%s) | aceptadas %d/%d", tried, reason, len(pairs), args.max_samples)
            continue
        used.add(gold["id"])
        seen_questions.add(question.lower())
        pairs.append((gold["id"], question, answer))
        log.info("[%d/%d] %s p.%d | %s", len(pairs), args.max_samples, gold["source"], gold["page"], question)

    log.info("Aceptadas %d de %d intentos | descartadas: %s", len(pairs), tried, dict(rejected))
    if len(pairs) < args.max_samples:
        log.warning("Solo se obtuvieron %d de %d muestras: no quedan fragmentos", len(pairs), args.max_samples)
    del model, tok
    free_memory()  # release the LLM before the embedding model is loaded
    if len(pairs) < 2:
        raise SystemExit("Se generaron muy pocas muestras válidas.")

    rng.shuffle(pairs)
    write_dataset(pairs, chunks, rng, args.unanswerable, log)
    mem_report(log, "dataset")


if __name__ == "__main__":
    main()
