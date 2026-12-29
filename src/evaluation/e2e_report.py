"""
src/evaluation/e2e_report.py
----------------------------
Score an end-to-end run: what the server decided against what it should have decided.

Inputs are the cases (src/evaluation/e2e_cases.py), the server's responses
(scripts/run_e2e.py) and, optionally, the separator comparison
(scripts/e2e_ablation.py). Pure Python, no model libraries.

The API masks Aadhaar numbers, so through the API an Aadhaar number counts as read
correctly when its last four digits match. The separator comparison runs the model
directly and scores every field in full.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

from src.decision.id_numbers import doc_kind, normalise_number
from src.training.scoring import field_correct, wilson

FIELDS = ("name", "dob", "doc_number", "doc_type")
# The reasons that stop each kind for the right reason. A broken check digit is caught either
# by the checksum, when the number is read as printed, or because the number read is not
# on the card, when the reader changed it.
FRAUD_REASON = {"face_impostor": ("FACE_MISMATCH",), "name_mismatch": ("NAME_MISMATCH",),
                "bad_checksum": ("AADHAAR_CHECKSUM_INVALID", "NUMBER_NOT_IN_TEXT"), "underage": ("UNDERAGE_CONFIRMED",)}


def rate(k: int, n: int) -> Dict:
    low, high = wilson(k, n) if n else (0.0, 0.0)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [round(low, 4), round(high, 4)]}


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolation percentile, q in [0, 100]."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return round(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo), 1)


def spread(values: Iterable[float]) -> Dict:
    xs = [v for v in values if v is not None]
    return {"n": len(xs), "p50": percentile(xs, 50), "p95": percentile(xs, 95),
            "max": round(max(xs), 1) if xs else None}


def api_field_correct(pred: Optional[Dict], gold: Dict, field: str, kind: str) -> bool:
    if field == "doc_number" and kind == "aadhaar":
        got = normalise_number((pred or {}).get("doc_number"))
        return len(got) >= 4 and got[-4:] == normalise_number(gold["doc_number"])[-4:]
    return field_correct(pred, gold, field)


def score_application(case: Dict, response: Dict) -> Dict:
    """One application: verdict, reasons, fields read, face score and timings."""
    body = response.get("body") or {}
    ok = response.get("status_code") == 200 and body.get("status") == "success"
    verdict = body.get("verdict") if ok else "ERROR"
    reasons = sorted({r["code"] for r in body.get("reasons", [])})
    docs = {}
    for kind, pred in zip(case["order"], (body.get("extracted_fields"), body.get("second_document_fields"))):
        docs[kind] = {f: api_field_correct(pred, case["gold"][kind], f, kind) for f in FIELDS}
    return {
        "id": case["id"],
        "kind": case["kind"],
        "expected": case["expected_verdict"],
        "verdict": verdict,
        "reasons": reasons,
        "fields": docs,
        "classifier_right": doc_kind(body.get("doc_type")) == case["order"][0] if ok else None,
        "type_from": ("clip" if body.get("doc_scores") else "text") if ok else None,
        "face_score": body.get("face_score") if ok else None,
        "timings_ms": body.get("timings_ms") or {},
        "client_ms": response.get("client_ms"),
    }


def summarise(cases: List[Dict], responses: List[Dict], cold_start_ms: Optional[float] = None,
              ablation: Optional[List[Dict]] = None) -> Dict:
    by_id = {r["id"]: r for r in responses}
    rows = [score_application(c, by_id[c["id"]]) for c in cases if c["id"] in by_id]
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)

    per_kind = {}
    for kind, group in kinds.items():
        entry = {
            "n": len(group),
            "verdicts": dict(Counter(r["verdict"] for r in group)),
            "as_expected": rate(sum(r["verdict"] == r["expected"] for r in group), len(group)),
        }
        if kind == "genuine":
            entry["approved"] = rate(sum(r["verdict"] == "APPROVED" for r in group), len(group))
            entry["held_up_by"] = dict(Counter(code for r in group if r["verdict"] != "APPROVED" for code in r["reasons"])
                                       .most_common())
        else:
            entry["not_approved"] = rate(sum(r["verdict"] not in ("APPROVED", "ERROR") for r in group), len(group))
            entry["expected_reason_found"] = rate(sum(any(c in r["reasons"] for c in FRAUD_REASON[kind]) for r in group),
                                                  len(group))
        per_kind[kind] = entry

    fields = {}
    for kind in ("aadhaar", "pan"):
        scored = [r["fields"][kind] for r in rows if kind in r["fields"]]
        fields[kind] = {f: rate(sum(s[f] for s in scored), len(scored)) for f in FIELDS}
        fields[kind]["all_four"] = rate(sum(all(s.values()) for s in scored), len(scored))

    same = [r["face_score"] for r in rows if r["kind"] != "face_impostor"]
    other = [r["face_score"] for r in rows if r["kind"] == "face_impostor"]
    steps = sorted({k for r in rows for k in r["timings_ms"]})
    out = {
        "applications": len(rows),
        "errors": sum(r["verdict"] == "ERROR" for r in rows),
        "verdict_as_expected": rate(sum(r["verdict"] == r["expected"] for r in rows), len(rows)),
        "by_kind": per_kind,
        "fields_via_api": fields,
        "classifier_first_document": rate(sum(bool(r["classifier_right"]) for r in rows), len(rows)),
        "document_type_from": "/".join(sorted({r.get("type_from") or "clip" for r in rows if r["verdict"] != "ERROR"})) or None,
        "face": {
            "same_person": {**spread(same), "not_detected": sum(s is None for s in same),
                            "min": min((s for s in same if s is not None), default=None)},
            "different_person": {**spread(other), "not_detected": sum(s is None for s in other)},
        },
        "latency_ms": {
            "cold_start": cold_start_ms,
            "per_application": spread(r["client_ms"] for r in rows),
            "steps": {s: spread(r["timings_ms"].get(s) for r in rows) for s in steps},
        },
        "rows": rows,
    }
    if ablation:
        out["separator_comparison"] = summarise_ablation(ablation)
    return out


def summarise_ablation(rows: List[Dict]) -> Dict:
    """Field accuracy of the model on the same OCR blocks, joined two ways."""
    out = {}
    for join in sorted({r["join"] for r in rows}):
        group = [r for r in rows if r["join"] == join]
        out[join] = {
            "documents": len(group),
            "all_four": rate(sum(r["score"]["all_fields"] for r in group), len(group)),
            "per_field": {f: rate(sum(r["score"]["fields"][f] for r in group), len(group)) for f in FIELDS},
            "llm_ms": spread(r["llm_ms"] for r in group),
        }
        # The "is it on the card?" check: of the readings it lets through, how many are wrong.
        passed = [r for r in group if not r.get("not_in_text", [])]
        out[join]["text_check"] = {"flagged": len(group) - len(passed),
                                   "wrong_among_passed": rate(sum(not r["score"]["all_fields"] for r in passed),
                                                              len(passed))}
    return out


def _pct(block: Dict) -> str:
    if not block or block["rate"] is None:
        return "–"
    lo, hi = block["ci95"]
    return f"{100 * block['rate']:.1f}% ({block['k']}/{block['n']}) [{100 * lo:.0f}–{100 * hi:.0f}]"


def markdown(m: Dict, run: Optional[Dict] = None) -> str:
    lines = ["# End-to-end run", ""]
    if run:
        lines += [f"- **{k}**: {v}" for k, v in run.items()] + [""]
    lines += [f"{m['applications']} applications, {m['errors']} server errors. "
              f"Verdict as expected: {_pct(m['verdict_as_expected'])}. Brackets are Wilson 95% intervals.", "",
              "## Verdicts", "", "| Kind | n | Approved | Review | Rejected | As expected | Expected reason found |",
              "|---|---|---|---|---|---|---|"]
    for kind, e in m["by_kind"].items():
        v = e["verdicts"]
        lines.append(f"| {kind} | {e['n']} | {v.get('APPROVED', 0)} | {v.get('MANUAL_REVIEW', 0)} | "
                     f"{v.get('REJECTED', 0)} | {_pct(e['as_expected'])} | {_pct(e.get('expected_reason_found'))} |")
    genuine = m["by_kind"].get("genuine")
    if genuine:
        lines += ["", f"Genuine applicants approved without a person: {_pct(genuine['approved'])}."]
        if genuine["held_up_by"]:
            lines.append("Reasons on the genuine applications that were not approved: "
                         + ", ".join(f"{k} ({v})" for k, v in genuine["held_up_by"].items()) + ".")
    lines += ["", "## Fields read through the API", "",
              "Aadhaar numbers come back masked, so they count as right when the last four digits match.", "",
              "| Card | name | dob | doc_number | doc_type | all four |", "|---|---|---|---|---|---|"]
    for kind, f in m["fields_via_api"].items():
        lines.append(f"| {kind} | " + " | ".join(_pct(f[x]) for x in (*FIELDS, "all_four")) + " |")
    source = {"clip": "Image classifier (CLIP)", "text": "Document type read from the text (no image classifier)"}
    label = source.get(m.get("document_type_from") or "clip", "Document type")
    lines += ["", f"{label} right about the first card: {_pct(m['classifier_first_document'])}.", ""]
    sep = m.get("separator_comparison")
    if sep:
        lines += ["## OCR text joined with spaces or with \" | \"", "",
                  "The same OCR blocks, given to the fine-tuned model two ways.", "",
                  "| Joined with | documents | all four fields | name | dob | doc_number | doc_type |",
                  "|---|---|---|---|---|---|---|"]
        for join, s in sep.items():
            lines.append(f"| `{join}` | {s['documents']} | {_pct(s['all_four'])} | "
                         + " | ".join(_pct(s["per_field"][f]) for f in FIELDS) + " |")
        lines += ["", "The check that every value read is printed on the card, applied to the same readings:", "",
                  "| Joined with | flagged for review | wrong among the rest |", "|---|---|---|"]
        lines += [f"| `{join}` | {s['text_check']['flagged']} | {_pct(s['text_check']['wrong_among_passed'])} |"
                  for join, s in sep.items()]
        lines.append("")
    face = m["face"]
    lines += ["## Faces", "", "| Selfie | n | median score | 95th percentile | not detected |", "|---|---|---|---|---|",
              f"| same person | {face['same_person']['n']} | {face['same_person']['p50']} | {face['same_person']['p95']} | "
              f"{face['same_person']['not_detected']} |",
              f"| different person | {face['different_person']['n']} | {face['different_person']['p50']} | "
              f"{face['different_person']['p95']} | {face['different_person']['not_detected']} |", ""]
    lat = m["latency_ms"]
    lines += ["## Time", "", f"First request, including model loading: {lat['cold_start']} ms.", "",
              "| Step | p50 ms | p95 ms | max ms |", "|---|---|---|---|",
              f"| whole application (client) | {lat['per_application']['p50']} | {lat['per_application']['p95']} | "
              f"{lat['per_application']['max']} |"]
    lines += [f"| {step} | {s['p50']} | {s['p95']} | {s['max']} |" for step, s in lat["steps"].items()]
    return "\n".join(lines) + "\n"
