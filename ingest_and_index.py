"""Step 1: PDFs -> chunks -> multilingual-e5-small embeddings (CPU) -> FAISS index.

Usage:
    python ingest_and_index.py [--create-sample] [--preview] [--keep-references]
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from common import (ART, CHUNKS_PATH, EMB_NAME, INDEX_PATH, PDF_DIR, free_memory, mem_report,
                    setup_logging)
from pdf_layout import extract_pages
from sample_pdfs import create_sample_pdfs

def is_junk(text):
    """Heuristic: drop tables of contents, dot leaders, credits/boilerplate and mostly non-text chunks."""
    t = text.strip()
    if len(t) < 80:
        return True
    letters = sum(ch.isalpha() for ch in t)
    if letters / len(t) < 0.6:
        return True
    if re.search(r"(\.\s?){8,}", t) or t.count("....") >= 2:  # dot leaders (índice)
        return True
    low = t.lower()
    boiler = ("isbn", "©", "derechos reservados", "impreso en", "diseñado e impreso", "créditos de cubierta",
              "publicado en", "licencia creative", "cc by", "cover photo", "cubrir photo")
    if sum(b in low for b in boiler) >= 1 and len(t) < 600:
        return True
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", default=str(PDF_DIR))
    ap.add_argument("--create-sample", action="store_true",
                    help="generate sample Spanish PDFs (also done automatically if the folder has no PDFs)")
    ap.add_argument("--chunk-size", type=int, default=450)
    ap.add_argument("--chunk-overlap", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--keep-references", action="store_true", help="keep bibliography entries")
    ap.add_argument("--preview", action="store_true",
                    help="only write the extracted chunks to artifacts/chunks_preview.txt (index is not touched)")
    ap.add_argument("--keep-junk", action="store_true", help="disable the junk/TOC/credits chunk filter")
    args = ap.parse_args()
    log = setup_logging()

    pdf_dir = Path(args.pdf_dir)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    ART.mkdir(exist_ok=True)

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        log.info("No hay PDFs en %s -> generando PDFs de ejemplo", pdf_dir)
        create_sample_pdfs(pdf_dir, log)
        pdfs = sorted(pdf_dir.glob("*.pdf"))
    elif args.create_sample:
        log.info("--create-sample ignorado: ya existen %d PDFs (no se sobrescriben)", len(pdfs))

    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
                                              separators=["\n\n", ". ", " ", ""], keep_separator="end")

    chunks, dropped = [], 0
    for pdf in pdfs:
        n_before = len(chunks)
        skipped = Counter()
        for page_no, text, stats in extract_pages(pdf, args.keep_references):
            skipped.update(stats)
            for piece in splitter.split_text(text):
                if not args.keep_junk and is_junk(piece):
                    dropped += 1
                    continue
                chunks.append({"id": len(chunks), "text": piece, "source": pdf.name, "page": page_no})
        log.info("%s: bloques usados=%d | omitidos: tabla/imagen=%d, cabecera/pie=%d, no es prosa=%d, "
                 "referencias=%d, notas al pie=%d", pdf.name, skipped["kept"], skipped["table_or_image"],
                 skipped["header_footer"], skipped["not_prose"], skipped["reference"], skipped["footnote"])
        log.info("%s: %d fragmentos", pdf.name, len(chunks) - n_before)
    if not chunks:
        raise SystemExit("No se extrajo texto de ningún PDF (¿están escaneados?).")
    log.info("Total: %d fragmentos de %d PDFs (descartados por filtro de ruido: %d)", len(chunks), len(pdfs), dropped)

    if args.preview:
        out = ART / "chunks_preview.txt"
        out.write_text("".join(f"===== {c['source']} | pag. {c['page']} | #{c['id']}\n{c['text']}\n\n"
                               for c in chunks), encoding="utf-8")
        log.info("Vista previa en %s (índice y chunks.json sin cambios)", out)
        return

    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMB_NAME, device="cpu")
    emb = model.encode([f"passage: {c['text']}" for c in chunks], batch_size=args.batch_size,
                       normalize_embeddings=True, show_progress_bar=True)
    emb = np.ascontiguousarray(emb, dtype="float32")
    del model
    free_memory()

    index = faiss.IndexFlatIP(emb.shape[1])  # inner product == cosine on normalized vectors
    index.add(emb)
    faiss.write_index(index, str(INDEX_PATH))
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)
    log.info("Guardado %s (%d vectores, dim %d) y %s", INDEX_PATH.name, index.ntotal, emb.shape[1],
             CHUNKS_PATH.name)
    mem_report(log, "ingest")


if __name__ == "__main__":
    main()
