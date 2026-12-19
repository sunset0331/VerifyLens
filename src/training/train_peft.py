"""
src/training/train_peft.py
--------------------------
QLoRA fine-tuning of Qwen2.5-1.5B-Instruct for OCR-text -> JSON field extraction.

Runs on one CUDA GPU (a Kaggle T4 is enough). The base model is loaded in 4-bit
NF4 with bitsandbytes and LoRA adapters are trained on top with PEFT. The loss
covers the assistant's JSON answer only; the system prompt, OCR text and
question are masked out.

Writes to --output-dir:
  adapter/            the LoRA adapter (adapter_config.json + adapter_model.safetensors)
  train_log.json      Trainer log history (train loss, validation loss, learning rate)
  run_info.json       arguments, library versions, trainable parameters, runtime

Usage:
    python -m src.training.train_peft --data-dir data/v2 --output-dir outputs/train
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import torch
from torch.utils.data import Dataset

from src.training.hardware import native_bf16

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_jsonl(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_row(tokenizer, messages: List[Dict], max_len: int) -> Dict | None:
    """Tokenise one conversation; labels are -100 everywhere except the answer.

    The prompt (everything up to the assistant turn) is located by character
    offset in the rendered chat text, so the mask does not depend on how the
    tokenizer merges tokens at the prompt/answer boundary.
    """
    prompt_text = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    if not full_text.startswith(prompt_text):
        raise ValueError("Chat template: the prompt is not a prefix of the full conversation.")
    enc = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
    if len(enc["input_ids"]) > max_len:
        return None
    boundary = len(prompt_text)
    labels = [
        tok if start >= boundary else -100
        for tok, (start, _end) in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": enc["input_ids"], "labels": labels}


class ChatDataset(Dataset):
    def __init__(self, rows: List[Dict], tokenizer, max_len: int):
        self.items = []
        self.skipped = 0
        for row in rows:
            item = encode_row(tokenizer, row["messages"], max_len)
            if item is None:
                self.skipped += 1
            else:
                self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict:
        return self.items[i]


class PadCollator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        width = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            pad = width - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


def library_versions() -> Dict[str, str]:
    import importlib.metadata as md

    out = {}
    for pkg in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            out[pkg] = "not installed"
    out["cuda_device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for VerifyLens field extraction.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=Path("data/v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Overrides --epochs when > 0 (smoke runs).")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-frac", type=float, default=0.03, help="Share of optimizer steps used for warmup.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--max-valid", type=int, default=200, help="Validation rows used for eval loss.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (4-bit loading uses bitsandbytes).")
    print("versions:", json.dumps(library_versions()), flush=True)
    set_seed(args.seed)
    use_bf16 = native_bf16()  # float16 on a T4: bfloat16 is only emulated there
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_rows = read_jsonl(args.data_dir / "train.jsonl")
    valid_rows = read_jsonl(args.data_dir / "valid.jsonl")[: args.max_valid]
    train_ds = ChatDataset(train_rows, tokenizer, args.max_len)
    valid_ds = ChatDataset(valid_rows, tokenizer, args.max_len)
    print(f"train rows {len(train_ds)} (skipped {train_ds.skipped}), valid rows {len(valid_ds)} (skipped {valid_ds.skipped})")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, dtype=compute_dtype
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=TARGET_MODULES,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,}")

    # Warmup as an explicit step count: newer transformers releases dropped
    # `warmup_ratio`, while `warmup_steps` (an int) works on every version.
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    warmup_steps = max(1, round(args.warmup_frac * total_steps))
    print(f"optimizer steps {total_steps}, warmup {warmup_steps}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(args.output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=10,
        eval_strategy="epoch" if args.max_steps <= 0 else "steps",
        eval_steps=None if args.max_steps <= 0 else max(1, args.max_steps),
        save_strategy="no",
        bf16=use_bf16,
        fp16=not use_bf16,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )

    start = time.time()
    trainer.train()
    runtime_s = time.time() - start
    final_eval = trainer.evaluate()

    model.save_pretrained(args.output_dir / "adapter")
    tokenizer.save_pretrained(args.output_dir / "adapter")
    (args.output_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    info = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "target_modules": TARGET_MODULES,
        "compute_dtype": str(compute_dtype),
        "optimizer_steps": total_steps,
        "warmup_steps": warmup_steps,
        "trainable_params": trainable,
        "total_params": total,
        "train_rows": len(train_ds),
        "valid_rows": len(valid_ds),
        "skipped_rows": {"train": train_ds.skipped, "valid": valid_ds.skipped},
        "runtime_seconds": round(runtime_s, 1),
        "final_eval": final_eval,
        "versions": library_versions(),
    }
    (args.output_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({"runtime_seconds": info["runtime_seconds"], "final_eval": final_eval}, indent=2))


if __name__ == "__main__":
    main()
