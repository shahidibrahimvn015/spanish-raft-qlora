"""Shared helpers for the Spanish RAFT pipeline (paths, prompts, memory utils, model loading)."""
import gc
import json
import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PDF_DIR = ROOT / "spanish_pdfs"
ART = ROOT / "artifacts"
INDEX_PATH = ART / "spanish_faiss.index"
CHUNKS_PATH = ART / "chunks.json"
TRAIN_PATH = ART / "train_raft_es.jsonl"
EVAL_PATH = ART / "eval_raft_es.jsonl"
ADAPTER_DIR = ART / "raft-qwen-es-adapter"
EVAL_OUT = ART / "eval_comparison.json"
UNANSWERABLE_PATH = ART / "eval_unanswerable_es.jsonl"

REFUSAL_ANSWER = "No hay información suficiente en los documentos para responder a la pregunta."

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
EMB_NAME = "intfloat/multilingual-e5-small"

SYSTEM_PROMPT = (
    "Eres un asistente que responde siempre en español. Responde únicamente con la "
    "información contenida en los fragmentos proporcionados. Si los fragmentos no "
    "contienen la respuesta, di que no hay información suficiente en los documentos."
)

# Hard limits requested for every script (GiB).
VRAM_LIMIT_GB = 3.6
RAM_LIMIT_GB = 6.5


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger("raft")


def free_memory():
    """Release Python + CUDA caches (call after `del model`)."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def mem_report(log, tag=""):
    """Log current VRAM / process RSS and warn when a ceiling is exceeded."""
    import resource
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024  # peak, KiB -> GiB
    msg = f"[mem{':' + tag if tag else ''}] peak RAM {rss_gb:.2f} GiB"
    try:
        import torch
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 1024 ** 3
            msg += f" | peak VRAM allocated {peak:.2f} GiB"
            if peak > VRAM_LIMIT_GB:
                log.warning("VRAM ceiling %.1f GiB exceeded", VRAM_LIMIT_GB)
    except ImportError:
        pass
    if rss_gb > RAM_LIMIT_GB:
        log.warning("RAM ceiling %.1f GiB exceeded", RAM_LIMIT_GB)
    log.info(msg)


def bnb_config():
    """4-bit NF4 + double quantization, fp16 compute."""
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_4bit_llm():
    from transformers import AutoModelForCausalLM
    import torch
    return AutoModelForCausalLM.from_pretrained(
        LLM_NAME, quantization_config=bnb_config(), device_map={"": 0},
        torch_dtype=torch.float16, low_cpu_mem_usage=True,
    )


def format_fragments(fragments):
    return "\n\n".join(f"Fragmento {i + 1}: {t}" for i, t in enumerate(fragments))


def build_user_message(fragments, question):
    return f"{format_fragments(fragments)}\n\nPregunta: {question}"


def chatml(system, user, assistant=None):
    """Qwen's exact ChatML layout. If `assistant` is None, ends with the generation prompt."""
    s = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    if assistant is not None:
        s += f"{assistant}<|im_end|>"
    return s


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
