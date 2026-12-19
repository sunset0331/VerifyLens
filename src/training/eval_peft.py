"""
src/training/eval_peft.py
-------------------------
Evaluates up to three systems on the extraction splits built by
src/training/dataset.py, with greedy decoding:

  base         the base model with the training prompt
  base_schema  the base model with a prompt that names the exact output keys and
               formats (dataset.SCHEMA_SYSTEM_PROMPT): the fair baseline, since the
               training prompt never tells the base model which keys to use
  lora         the fine-tuned model with the training prompt

The base model is loaded once in 4-bit (the same quantisation used in training).
With --adapter, the LoRA adapter is attached and the base systems are scored with
the adapter disabled, so every system shares the exact same weights underneath.

Writes to --out:
  predictions/<system>_<split>.jsonl   every prompt id, raw output, parsed JSON, gold, score
  metrics.json                         per system, per split: rates with Wilson 95 % intervals
  metrics.md                           the same as Markdown tables

Usage:
    python -m src.training.eval_peft --data-dir data/v2 --adapter outputs/train/adapter --out outputs/eval
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path
from typing import Dict, List

import torch

from src.training.dataset import with_schema_prompt
from src.training.hardware import native_bf16
from src.training.scoring import markdown_report, parse_json_output, score_row, summarise

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SPLITS = ["test_seen", "test_unseen", "test_noise_00", "test_noise_04", "test_noise_08", "test_noise_12"]


def read_jsonl(path: Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.inference_mode()
def generate(model, tokenizer, prompts: List[str], batch_size: int, max_new_tokens: int) -> tuple[List[str], float]:
    outputs: List[str] = []
    start = time.time()
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = gen[:, enc["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    ms_per_doc = (time.time() - start) * 1000 / max(1, len(prompts))
    return outputs, ms_per_doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs LoRA field extraction.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/v2"))
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    parser.add_argument(
        "--systems", nargs="+", choices=["base", "base_schema", "lora"], default=None,
        help="Default: base and base_schema, plus lora when --adapter is given.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Rows per split (0 = all).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("outputs/eval"))
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required (4-bit loading uses bitsandbytes).")
    compute_dtype = torch.bfloat16 if native_bf16() else torch.float16

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, dtype=compute_dtype
    )
    systems = args.systems or ["base", "base_schema"] + (["lora"] if args.adapter is not None else [])
    if "lora" in systems and args.adapter is None:
        raise SystemExit("--systems lora needs --adapter.")
    if args.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    (args.out / "predictions").mkdir(parents=True, exist_ok=True)
    metrics: Dict[str, Dict] = {s: {} for s in systems}

    for split in args.splits:
        path = args.data_dir / f"{split}.jsonl"
        if not path.exists():
            print(f"skip {split}: {path} not found")
            continue
        rows = read_jsonl(path)
        if args.limit:
            rows = rows[: args.limit]
        for system in systems:
            convs = [r["messages"][:-1] for r in rows]
            if system == "base_schema":
                convs = [with_schema_prompt(c) for c in convs]
            prompts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True) for c in convs]
            adapter_off = system != "lora" and args.adapter is not None
            ctx = model.disable_adapter() if adapter_off else contextlib.nullcontext()
            with ctx:
                raw, ms_per_doc = generate(model, tokenizer, prompts, args.batch_size, args.max_new_tokens)
            scored = []
            with open(args.out / "predictions" / f"{system}_{split}.jsonl", "w", encoding="utf-8") as f:
                for row, out in zip(rows, raw):
                    pred = parse_json_output(out)
                    rec = {
                        "id": row["meta"]["id"],
                        "meta": row["meta"],
                        "raw": out,
                        "pred": pred,
                        "gold": row["gold"],
                        "score": score_row(pred, row["gold"]),
                    }
                    scored.append(rec)
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            summary = summarise(scored)
            summary["ms_per_doc"] = round(ms_per_doc, 1)
            metrics[system][split] = summary
            print(
                f"{system:<11} {split:<14} n={summary['n']:<4} "
                f"all-fields {summary['all_fields_exact']['rate']}  valid-json {summary['valid_json']['rate']}  "
                f"{summary['ms_per_doc']} ms/doc"
            )

    run = {
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "limit": args.limit,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
        "quantisation": "4-bit NF4 (bitsandbytes), double quant",
        "compute_dtype": str(compute_dtype),
        "device": torch.cuda.get_device_name(0),
    }
    (args.out / "metrics.json").write_text(json.dumps({"run": run, "metrics": metrics}, indent=2))
    (args.out / "metrics.md").write_text(markdown_report(metrics, run))
    print(f"wrote {args.out / 'metrics.json'} and metrics.md")


if __name__ == "__main__":
    main()
