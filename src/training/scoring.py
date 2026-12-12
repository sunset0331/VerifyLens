"""
src/training/scoring.py
-----------------------
Scoring for the field-extraction evaluation. Pure Python, no model libraries.

A prediction is the JSON object the model returned (or None if it did not
return parseable JSON). Each field is compared with the gold value after a
field-specific normalisation, so that formatting differences that carry no
information are not counted as errors:

  name        case-folded, internal whitespace collapsed
  dob         parsed as day/month/year (separators / - . or spaces), zero-padded
  doc_number  case-folded, spaces and hyphens removed ("1234 5678 9012" == "123456789012")
  doc_type    case-folded, internal whitespace collapsed

Everything else must match exactly. Rates come with Wilson 95 % intervals.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

FIELDS: Tuple[str, ...] = ("name", "dob", "doc_number", "doc_type")

_DATE_RE = re.compile(r"^\s*(\d{1,2})\s*[/\-. ]\s*(\d{1,2})\s*[/\-. ]\s*(\d{4})\s*$")


def parse_json_output(raw: str) -> Optional[Dict]:
    """Return the first JSON object in the model output, or None."""
    if raw is None:
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _collapse(value: str) -> str:
    return " ".join(value.split()).casefold()


def normalise(field: str, value) -> Optional[str]:
    """Normalise one field value for comparison. None stays None."""
    if value is None:
        return None
    value = str(value)
    if field == "dob":
        m = _DATE_RE.match(value)
        if m:
            d, mth, y = m.groups()
            return f"{int(d):02d}/{int(mth):02d}/{y}"
        return _collapse(value)
    if field == "doc_number":
        return re.sub(r"[\s\-]", "", value).casefold()
    return _collapse(value)


def field_correct(pred: Optional[Dict], gold: Dict, field: str) -> bool:
    if pred is None or field not in pred:
        return False
    p, g = normalise(field, pred.get(field)), normalise(field, gold.get(field))
    return p is not None and p == g


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _rate(k: int, n: int) -> Dict:
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def score_row(pred: Optional[Dict], gold: Dict, fields: Sequence[str] = FIELDS) -> Dict:
    per_field = {f: field_correct(pred, gold, f) for f in fields}
    return {
        "valid_json": pred is not None,
        "fields": per_field,
        "all_fields": all(per_field.values()),
    }


def summarise(scored: Iterable[Dict], fields: Sequence[str] = FIELDS) -> Dict:
    """Aggregate scored rows. Each row needs `score` (from score_row) and `meta`."""
    rows = list(scored)
    n = len(rows)

    def block(subset: List[Dict]) -> Dict:
        m = len(subset)
        return {
            "n": m,
            "valid_json": _rate(sum(r["score"]["valid_json"] for r in subset), m),
            "all_fields_exact": _rate(sum(r["score"]["all_fields"] for r in subset), m),
            "per_field": {f: _rate(sum(r["score"]["fields"][f] for r in subset), m) for f in fields},
        }

    by_kind: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        by_kind[r["meta"]["doc_kind"]].append(r)

    out = block(rows)
    out["n"] = n
    out["by_doc_kind"] = {k: block(v) for k, v in sorted(by_kind.items())}
    return out


def _pct(rate_block: Dict) -> str:
    if not rate_block or rate_block.get("rate") is None:
        return "–"
    lo, hi = rate_block["ci95"]
    return f"{rate_block['rate'] * 100:.1f}% [{lo * 100:.1f}–{hi * 100:.1f}]"


def markdown_report(metrics: Dict[str, Dict[str, Dict]], run: Optional[Dict] = None) -> str:
    """Render {system: {split: summary}} as Markdown tables (rates with 95 % CIs)."""
    systems = list(metrics)
    splits: List[str] = []
    for s in systems:
        for split in metrics[s]:
            if split not in splits:
                splits.append(split)

    lines = ["# Field-extraction evaluation", ""]
    if run:
        lines.append(
            f"Model `{run.get('model')}`, {run.get('quantisation')}, {run.get('decoding')} decoding, "
            f"device {run.get('device')}. Rates are exact matches after normalisation, "
            "with Wilson 95 % intervals in brackets."
        )
        lines.append("")

    lines += ["## All four fields correct", "", "| Split | n | " + " | ".join(systems) + " |",
              "|---|---|" + "---|" * len(systems)]
    for split in splits:
        n = next((metrics[s][split]["n"] for s in systems if split in metrics[s]), 0)
        cells = [_pct(metrics[s].get(split, {}).get("all_fields_exact")) for s in systems]
        lines.append(f"| {split} | {n} | " + " | ".join(cells) + " |")

    for split in splits:
        lines += ["", f"## Per field: {split}", "", "| Field | " + " | ".join(systems) + " |",
                  "|---|" + "---|" * len(systems)]
        for field in list(FIELDS) + ["valid_json"]:
            cells = []
            for s in systems:
                summary = metrics[s].get(split, {})
                block = summary.get("valid_json") if field == "valid_json" else summary.get("per_field", {}).get(field)
                cells.append(_pct(block))
            lines.append(f"| {field} | " + " | ".join(cells) + " |")
        speed = [f"{metrics[s].get(split, {}).get('ms_per_doc', '–')}" for s in systems]
        lines.append("| ms per document | " + " | ".join(speed) + " |")

    return "\n".join(lines) + "\n"
