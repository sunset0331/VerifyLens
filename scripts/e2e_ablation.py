"""Give the fine-tuned model the same OCR blocks joined two ways, and score both.

Usage (from the repo root, with the models installed):
    python scripts/e2e_ablation.py --cases <dir> --out <file.jsonl> [--documents 60]

Before this change the server joined PaddleOCR's text blocks with spaces, while the
model was trained on text separated by " | ". This runs OCR once per card from the
end-to-end set, then asks the configured extractor (VERIFYLENS_EXTRACTION_MODE,
VERIFYLENS_HF_ADAPTER) to read the text joined each way. Every field is scored in
full, Aadhaar numbers included, because nothing here goes through the API.
"""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision.text_check import text_problems  # noqa: E402
from src.document.extractor_router import get_extractor  # noqa: E402
from src.training.scoring import score_row  # noqa: E402
from src.utils.config import config  # noqa: E402
from src.utils.runtime import apply_cpu_threads  # noqa: E402

JOINS = (" ", " | ")
FIELDS = ("name", "dob", "doc_number", "doc_type")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--documents", type=int, default=60)
    args = parser.parse_args()

    apply_cpu_threads(config.runtime.cpu_threads)
    ex = config.extraction
    extractor = get_extractor(mode=ex.mode, ocr_llm_model=ex.ocr_llm_model, ocr_llm_adapter_path=ex.ocr_llm_adapter_path,
                              ocr_llm_max_tokens=ex.ocr_llm_max_tokens, hf_model=ex.hf_model,
                              hf_adapter=ex.hf_adapter or None, gguf_model=ex.gguf_model or None,
                              cpu_threads=config.runtime.cpu_threads)
    ocr = extractor._get_ocr()

    cases = [json.loads(line) for line in (args.cases / "cases.jsonl").read_text().splitlines() if line.strip()]
    # Take the cases in turn from each kind of application, so every kind is represented.
    by_kind = {}
    for case in cases:
        by_kind.setdefault(case["kind"], []).append(case)
    turns = [c for group in zip(*by_kind.values()) for c in group]
    rest = [c for c in cases if c not in turns]
    cards = [(case, kind) for case in turns + rest for kind in ("aadhaar", "pan")][: args.documents]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for i, (case, kind) in enumerate(cards, start=1):
            blocks = [text for text, _ in ocr.get_raw_text_blocks(Image.open(args.cases / case["files"][kind]))]
            gold = case["gold"][kind]
            for join in JOINS:
                text = join.join(blocks)
                res = extractor.extract_text(text)
                pred = {k: v for k, v in res.fields.to_dict().items() if k in FIELDS} if res.json_valid else None
                row = {"doc": f"{case['id']}_{kind}", "kind": kind, "join": join, "blocks": blocks,
                       "pred": pred, "gold": {k: gold[k] for k in FIELDS}, "score": score_row(pred, gold, FIELDS),
                       "not_in_text": text_problems(pred or {}, text), "llm_ms": res.latency_ms,
                       "raw_output": res.raw_output}
                f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[{i}/{len(cards)}] {case['id']} {kind}", flush=True)


if __name__ == "__main__":
    main()
