"""Step 3: QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the Spanish RAFT dataset.

Usage:
    python train_qlora.py [--epochs 3] [--max-seq-length 1024]

Note: written against trl>=1.x, where SFTConfig's `max_seq_length` is called `max_length`.
"""
import argparse

from common import (ADAPTER_DIR, ART, SYSTEM_PROMPT, TRAIN_PATH, build_user_message, chatml, free_memory,
                    load_4bit_llm, load_tokenizer, mem_report, read_jsonl, setup_logging)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--output-dir", default=str(ADAPTER_DIR))
    args = ap.parse_args()
    log = setup_logging()

    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTConfig, SFTTrainer

    rows = read_jsonl(TRAIN_PATH)
    # Prompt/completion split -> loss is computed on the assistant answer only (completion_only_loss).
    # The trainer appends EOS (<|im_end|> for Qwen-Instruct) to the completion itself.
    prompts = [chatml(SYSTEM_PROMPT, build_user_message(r["fragments"], r["question"])) for r in rows]
    completions = [r["answer"] for r in rows]
    texts = [p + c + "<|im_end|>" for p, c in zip(prompts, completions)]
    ds = Dataset.from_dict({"prompt": prompts, "completion": completions})
    log.info("%d ejemplos de entrenamiento. Ejemplo:\n%s", len(ds), texts[0])

    tok = load_tokenizer()
    lens = [len(tok(t)["input_ids"]) for t in texts]
    log.info("Longitud en tokens: max=%d media=%.0f (límite %d)", max(lens), sum(lens) / len(lens),
             args.max_seq_length)

    model = load_4bit_llm()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    mem_report(log, "after-load")

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])

    cfg = SFTConfig(
        output_dir=str(ART / "trainer_tmp"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,
        max_length=args.max_seq_length,
        completion_only_loss=True,
        packing=False,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        lr_scheduler_type="cosine",
        warmup_steps=2,
        seed=42,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)
    ex = trainer.train_dataset[0]
    if "labels" in ex:
        trained = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
        log.info("Tokens con pérdida: %d de %d -> %r", len(trained), len(ex["input_ids"]), tok.decode(trained))
    # TRL casts trainable (LoRA) params of quantized models to bf16, which breaks fp16 GradScaler.
    # Keep fp32 master weights for the adapters (standard fp16 mixed-precision setup).
    for p in trainer.model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainer.model.print_trainable_parameters()
    trainer.train()
    mem_report(log, "train")

    trainer.model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    log.info("Adaptador LoRA guardado en %s", args.output_dir)

    del trainer, model
    free_memory()


if __name__ == "__main__":
    main()
