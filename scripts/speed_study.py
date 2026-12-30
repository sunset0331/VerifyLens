"""What each language-model back end and OCR setting costs in accuracy, and saves in time, on CPU.

Subcommands, run from the repo root (kaggle/speed_cpu/run.py calls them in order):

  merge     fold the LoRA adapter into the base model; save it in float32 (safetensors)
  quantize  turn the merged model's F16 GGUF (from llama.cpp's convert script) into Q8_0,
            Q5_K_M and Q4_K_M files
  ocr       read N test cards with one OCR setting: the text blocks and milliseconds per card
  llm       give one back end the OCR text of those cards: fields, score, milliseconds per card
  report    summarise every run into speed_study.json and speed_report.md

The cards are the end-to-end set's (src/evaluation/e2e_cases.py, taken in turn by kind),
so the numbers line up with the end-to-end report. Each timed step runs in its own
process, pinned to the same cores, so one back end's memory or threads never slow another.
Every field is scored in full, Aadhaar numbers included: nothing here goes through the API.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FIELDS = ("name", "dob", "doc_number", "doc_type")
QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")
# OCR settings: (page preprocessing, models). None leaves PaddleOCR's default, as the
# server has run so far.
OCR_SETTINGS = {
    "default": (None, "default"),
    "no_page_preprocess": (False, "default"),
    "no_page_preprocess_mobile": (False, "mobile"),
}


def peak_rss_mb() -> Optional[int]:
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024)
    except OSError:
        return None
    return None


def _jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ── merge and quantize ───────────────────────────────────────────────────────

def merge(base: str, adapter: str, out: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print(f"merged {adapter} into {base} -> {out}")


def quantize(f16: Path, out_dir: Path, quants=QUANTS) -> Dict[str, Path]:
    """llama.cpp's quantizer, called through llama-cpp-python (no separate binary needed)."""
    import llama_cpp

    written = {}
    for q in quants:
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = getattr(llama_cpp, f"LLAMA_FTYPE_MOSTLY_{q}")
        params.nthread = os.cpu_count() or 1
        dst = out_dir / f"verifylens-{q.lower()}.gguf"
        t0 = time.time()
        code = llama_cpp.llama_model_quantize(str(f16).encode(), str(dst).encode(), ctypes.byref(params))
        if code != 0:
            raise SystemExit(f"quantizing to {q} failed with code {code}")
        print(f"{q}: {dst.stat().st_size / 2**20:.0f} MiB in {time.time() - t0:.0f} s")
        written[q] = dst
    return written


# ── OCR ──────────────────────────────────────────────────────────────────────

def run_ocr(cases_dir: Path, n: int, setting: str, out: Path) -> None:
    from PIL import Image

    from src.decision.text_check import text_problems
    from src.document.ocr import OCRExtractor
    from src.document.ocr_llm_extractor import BLOCK_SEPARATOR
    from src.evaluation.e2e_cases import cards_in_turns, load_cases
    from src.utils.config import config

    preprocess, models = OCR_SETTINGS[setting]
    ocr = OCRExtractor(cpu_threads=config.runtime.cpu_threads, mkldnn=config.runtime.ocr_mkldnn,
                       doc_preprocess=preprocess, models=models)
    cards = cards_in_turns(load_cases(cases_dir), n)
    t0 = time.perf_counter()
    ocr.get_raw_text_blocks(Image.open(cases_dir / cards[0][0]["files"][cards[0][1]]))  # load and warm, not timed
    load_s = round(time.perf_counter() - t0, 1)
    with open(out, "w") as f:
        for i, (case, kind) in enumerate(cards, start=1):
            image = Image.open(cases_dir / case["files"][kind])
            t0 = time.perf_counter()
            blocks = [text for text, _ in ocr.get_raw_text_blocks(image)]
            ms = round((time.perf_counter() - t0) * 1000, 1)
            gold = {k: case["gold"][kind][k] for k in FIELDS}
            f.write(json.dumps({"doc": f"{case['id']}_{kind}", "kind": kind, "setting": setting, "blocks": blocks,
                                "ms": ms, "gold": gold,
                                "gold_not_in_text": text_problems(gold, BLOCK_SEPARATOR.join(blocks))}) + "\n")
            print(f"[{setting} {i}/{len(cards)}] {case['id']} {kind}: {ms:.0f} ms", flush=True)
    meta = {"setting": setting, "load_and_first_card_s": load_s, "models": ocr.model_names, "peak_rss_mb": peak_rss_mb()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


# ── language model ───────────────────────────────────────────────────────────

def build_backend(backend: str, model: str, base: str, adapter: Optional[str]):
    from src.utils.config import config
    from src.utils.runtime import apply_cpu_threads

    threads = config.runtime.cpu_threads
    if backend == "gguf":
        from src.document.gguf_ocr_llm_extractor import GGUFOCRLLMExtractor

        return GGUFOCRLLMExtractor(model_path=model, tokenizer_model=base, n_threads=threads)
    apply_cpu_threads(threads)
    from src.document.hf_ocr_llm_extractor import HFOCRLLMExtractor

    if backend == "hf_peft":
        return HFOCRLLMExtractor(model_path=base, adapter_path=adapter)
    if backend == "hf_merged":
        return HFOCRLLMExtractor(model_path=model, adapter_path=None)
    raise SystemExit(f"unknown back end {backend!r}")


def run_llm(texts: Path, backend: str, name: str, out: Path, model: str, base: str, adapter: Optional[str]) -> None:
    from src.document.ocr_llm_extractor import BLOCK_SEPARATOR
    from src.training.scoring import score_row

    t0 = time.perf_counter()
    extractor = build_backend(backend, model, base, adapter)
    load_s = round(time.perf_counter() - t0, 1)
    rows = _jsonl(texts)
    with open(out, "w") as f:
        for i, row in enumerate(rows, start=1):
            res = extractor.extract_text(BLOCK_SEPARATOR.join(row["blocks"]))
            pred = {k: v for k, v in res.fields.to_dict().items() if k in FIELDS} if res.json_valid else None
            f.write(json.dumps({"doc": row["doc"], "kind": row["kind"], "llm": name, "ocr": row["setting"],
                                "pred": pred, "score": score_row(pred, row["gold"], FIELDS), "ms": res.latency_ms,
                                "raw_output": res.raw_output}) + "\n")
            print(f"[{name} on {row['setting']} {i}/{len(rows)}] {row['doc']}: {res.latency_ms:.0f} ms", flush=True)
    size = Path(model).stat().st_size if backend == "gguf" and Path(model).is_file() else None
    meta = {"llm": name, "backend": backend, "model": model, "load_s": load_s, "peak_rss_mb": peak_rss_mb(),
            "file_mb": round(size / 2**20) if size else None}
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))


# ── report ───────────────────────────────────────────────────────────────────

def percentile(values: List[float], q: float) -> Optional[float]:
    from src.evaluation.e2e_report import percentile as pct

    return pct(sorted(values), q) if values else None


def summarise(folder: Path) -> Dict:
    from src.evaluation.e2e_report import rate

    llm, ocr = [], []
    for path in sorted(folder.glob("llm__*.jsonl")):
        rows = _jsonl(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text()) if path.with_suffix(".meta.json").exists() else {}
        ms = [r["ms"] for r in rows if r["ms"] is not None]
        llm.append({
            "llm": rows[0]["llm"] if rows else path.stem, "ocr": rows[0]["ocr"] if rows else None, "cards": len(rows),
            "all_four": rate(sum(r["score"]["all_fields"] for r in rows), len(rows)),
            "fields": {f: rate(sum(r["score"]["fields"][f] for r in rows), len(rows)) for f in FIELDS},
            "valid_json": rate(sum(r["score"]["valid_json"] for r in rows), len(rows)),
            "ms_p50": percentile(ms, 50), "ms_p95": percentile(ms, 95), **{k: meta.get(k) for k in
                                                                           ("load_s", "peak_rss_mb", "file_mb")},
        })
    for path in sorted(folder.glob("ocr__*.jsonl")):
        rows = _jsonl(path)
        meta = json.loads(path.with_suffix(".meta.json").read_text()) if path.with_suffix(".meta.json").exists() else {}
        ms = [r["ms"] for r in rows]
        ocr.append({
            "setting": rows[0]["setting"] if rows else path.stem, "cards": len(rows),
            "gold_all_in_text": rate(sum(not r["gold_not_in_text"] for r in rows), len(rows)),
            "ms_p50": percentile(ms, 50), "ms_p95": percentile(ms, 95), "models": meta.get("models"),
            "load_and_first_card_s": meta.get("load_and_first_card_s"), "peak_rss_mb": meta.get("peak_rss_mb"),
        })
    return {"llm": llm, "ocr": ocr}


def markdown(s: Dict, run: Dict) -> str:
    from src.evaluation.e2e_report import _pct

    ms = lambda v: "–" if v is None else f"{v / 1000:.1f}"  # noqa: E731
    lines = ["# Speed study on CPU", ""] + [f"- **{k}**: {v}" for k, v in run.items()] + [
        "", "Brackets are Wilson 95% intervals. Times are per card, on the cores listed above.", "",
        "## Language model, on the same OCR text", "",
        "| Back end | OCR | cards | all four fields | name | dob | doc_number | doc_type | p50 s | p95 s | load s | file MiB | peak RSS MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in s["llm"]:
        lines.append(f"| {r['llm']} | {r['ocr']} | {r['cards']} | {_pct(r['all_four'])} | "
                     + " | ".join(_pct(r["fields"][f]) for f in FIELDS)
                     + f" | {ms(r['ms_p50'])} | {ms(r['ms_p95'])} | {r['load_s'] if r['load_s'] is not None else '–'} | "
                     f"{r['file_mb'] or '–'} | {r['peak_rss_mb'] or '–'} |")
    lines += ["", "## OCR settings", "",
              "| Setting | models | cards | every true field in the text | p50 s | p95 s | load + first card s | peak RSS MiB |",
              "|---|---|---|---|---|---|---|---|"]
    for r in s["ocr"]:
        models = r["models"] or {}
        names = "/".join(v for v in (models.get("detection"), models.get("recognition")) if v) or "PaddleOCR default"
        lines.append(f"| {r['setting']} | {names} | {r['cards']} | {_pct(r['gold_all_in_text'])} | {ms(r['ms_p50'])} | "
                     f"{ms(r['ms_p95'])} | {r['load_and_first_card_s']} | {r['peak_rss_mb'] or '–'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--base", required=True)
    m.add_argument("--adapter", required=True)
    m.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("quantize")
    q.add_argument("--f16", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    o = sub.add_parser("ocr")
    o.add_argument("--cases", type=Path, required=True)
    o.add_argument("--cards", type=int, required=True)
    o.add_argument("--setting", choices=sorted(OCR_SETTINGS), required=True)
    o.add_argument("--out", type=Path, required=True)
    lm = sub.add_parser("llm")
    lm.add_argument("--texts", type=Path, required=True, help="an ocr__*.jsonl file")
    lm.add_argument("--backend", choices=("hf_peft", "hf_merged", "gguf"), required=True)
    lm.add_argument("--name", required=True)
    lm.add_argument("--model", default="", help="merged folder (hf_merged) or .gguf file (gguf)")
    lm.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    lm.add_argument("--adapter", default=None)
    lm.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("report")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument("--run-info", type=Path, default=None)
    args = parser.parse_args()

    if args.cmd == "merge":
        merge(args.base, args.adapter, args.out)
    elif args.cmd == "quantize":
        quantize(args.f16, args.out)
    elif args.cmd == "ocr":
        run_ocr(args.cases, args.cards, args.setting, args.out)
    elif args.cmd == "llm":
        run_llm(args.texts, args.backend, args.name, args.out, args.model, args.base, args.adapter)
    else:
        run = json.loads(args.run_info.read_text()) if args.run_info else {}
        s = summarise(args.dir)
        (args.dir / "speed_study.json").write_text(json.dumps({"run": run, **s}, indent=2))
        (args.dir / "speed_report.md").write_text(markdown(s, run))
        print(markdown(s, run))


if __name__ == "__main__":
    main()
