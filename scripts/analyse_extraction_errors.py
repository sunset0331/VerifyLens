"""
scripts/analyse_extraction_errors.py
------------------------------------
Error analysis for one system's predictions from src/training/eval_peft.py.

The prediction files do not store the OCR text, so the dataset is rebuilt from the same seed with
`python -m src.training.dataset --output <dir>` and joined by row id (the script stops if the gold values differ).

For each split it reports:
  - how the wrong fields fail: copied verbatim from the OCR text, or within one character of the truth;
  - the name errors on clean text (examples);
  - an in-text guard: flag a document when an extracted name word, document number or date of birth does not
    appear in its OCR text. Rows: documents auto-accepted, wrong among them, sent to review, wrong without the guard.

Usage:
    python -m src.training.dataset --output /tmp/v2
    python scripts/analyse_extraction_errors.py --predictions outputs/eval/predictions --data /tmp/v2 \\
        --out results/peft/error_analysis.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.scoring import normalise  # noqa: E402

SPLITS = ["test_noise_00", "test_seen", "test_unseen", "test_noise_04", "test_noise_08", "test_noise_12"]
CHECKED = ["name", "doc_number", "dob"]


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def not_in_text(field: str, value, ocr: str) -> bool:
    """True when the extracted value cannot be found in the OCR text (names word by word: passports print the
    surname and given name as separate fields)."""
    if value is None:
        return True
    ocr = ocr.casefold()
    if field == "name":
        words = set(re.findall(r"[a-z0-9]+", ocr))
        return any(w not in words for w in re.findall(r"[a-z0-9]+", str(value).casefold()))
    return re.sub(r"[\s-]", "", str(value).casefold()) not in re.sub(r"[\s-]", "", ocr)


def read(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--system", default="lora")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    failures, guard, clean_names = [], [], []
    for split in SPLITS:
        pred_path = args.predictions / f"{args.system}_{split}.jsonl"
        if not pred_path.exists():
            continue
        rows = {r["meta"]["id"]: r for r in read(args.data / f"{split}.jsonl")}
        preds = read(pred_path)
        if any(rows[p["id"]]["gold"] != p["gold"] for p in preds):
            raise SystemExit(f"{split}: the rebuilt dataset does not match the predictions (seed or version differs)")
        ocr = {p["id"]: rows[p["id"]]["messages"][1]["content"] for p in preds}

        for field in CHECKED:
            wrong = [p for p in preds if not p["score"]["fields"][field]]
            values = [(p, (p["pred"] or {}).get(field)) for p in wrong]
            copied = sum(v is not None and str(v) in ocr[p["id"]] for p, v in values)
            near = sum(v is not None and edit_distance(normalise(field, p["gold"][field]) or "",
                                                       normalise(field, v) or "") <= 1 for p, v in values)
            failures.append((split, field, len(preds), len(wrong), copied, near))
        if split == "test_noise_00":
            clean_names = [(p["gold"]["name"], (p["pred"] or {}).get("name")) for p in preds
                           if not p["score"]["fields"]["name"]]

        accepted = [p for p in preds if not any(not_in_text(f, (p["pred"] or {}).get(f), ocr[p["id"]])
                                                for f in CHECKED)]
        guard.append((split, len(preds), len(accepted), sum(not p["score"]["all_fields"] for p in accepted),
                      sum(not p["score"]["all_fields"] for p in preds)))

    lines = [f"# Error analysis: `{args.system}`", "",
             "## How wrong fields fail", "",
             "| Split | Field | Documents | Wrong | Copied verbatim from the OCR text | Within one character |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {s} | {f} | {n} | {w} | {c} | {near} |" for s, f, n, w, c, near in failures]
    lines += ["", f"## Name errors on clean text ({len(clean_names)})", "", "| Truth | Extracted |", "|---|---|"]
    lines += [f"| {g} | {p} |" for g, p in clean_names]
    lines += ["", "## In-text guard", "",
              "A document is sent to review when an extracted name word, document number or date of birth does not",
              "appear in its OCR text. The rule has no tuned thresholds, but it was chosen after reading these errors,",
              "so these numbers are exploratory.", "",
              "| Split | Documents | Auto-accepted | Wrong among auto-accepted | Sent to review | Wrong without the guard |",
              "|---|---|---|---|---|---|"]
    for s, n, a, wa, w in guard:
        lines.append(f"| {s} | {n} | {a} ({a / n:.0%}) | {wa} ({wa / max(a, 1):.1%}) | {n - a} | {w} ({w / n:.0%}) |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
