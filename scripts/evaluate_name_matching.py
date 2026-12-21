"""Choose the name-matching cut-offs on the dev pairs and report them on the test pairs.

Usage (from the repo root):
    python scripts/evaluate_name_matching.py            # writes results/decision/name_matching.{json,md}

Two cut-offs turn a score into APPROVE (>= high), REJECT (< low) or REVIEW. They
minimise the expected cost per application under stated assumptions: what a
manual review, a wrongly approved and a wrongly rejected applicant cost, how
often two documents really belong to different people, and how common each kind
of name variation is. Those assumptions are inputs, not measurements; the
report shows how the cut-offs move when they change.
"""

import argparse
import difflib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision.name_match import name_similarity  # noqa: E402
from src.decision.name_pairs import DIFFERENT, SAME, build_pairs  # noqa: E402
from src.training.scoring import wilson  # noqa: E402

COSTS = {"review": 1.0, "false_approve": 200.0, "false_reject": 20.0}
DIFFERENT_RATE = 0.02
# Assumed share of each kind among same-person and different-person applications.
MIX = {
    "identical": 0.50, "reordered": 0.08, "first_name_initial": 0.08, "middle_part_dropped": 0.12, "title_added": 0.02,
    "parts_joined": 0.04, "spelling_variant": 0.08, "one_ocr_error": 0.08,
    "unrelated": 0.40, "same_surname": 0.30, "same_first_name": 0.10, "look_alike_first_name": 0.15, "initial_wrong": 0.05,
}


def token_sort_ratio(a, b):
    """Baseline: standard-library string similarity on alphabetically sorted words."""
    clean = [" ".join(sorted(x.lower().replace(".", "").split())) for x in (a, b)]
    return difflib.SequenceMatcher(None, *clean).ratio()


def exact(a, b):
    return float(a.lower().split() == b.lower().split())


METHODS = {"exact": exact, "token_sort": token_sort_ratio, "name_matcher": name_similarity}


def weights(pairs, different_rate):
    kinds = np.array([p["kind"] for p in pairs])
    w = np.zeros(len(pairs))
    for kind, share in MIX.items():
        m = kinds == kind
        w[m] = share * (different_rate if kind in DIFFERENT else 1 - different_rate) / m.sum()
    return w


def expected_cost(scores, same, w, low, high, costs):
    approve, reject = scores >= high, scores < low
    review = ~approve & ~reject
    return float(costs["review"] * w[review].sum() + costs["false_approve"] * w[approve & ~same].sum()
                 + costs["false_reject"] * w[reject & same].sum())


def best_cutoffs(scores, same, w, costs):
    grid = np.round(np.arange(0.0, 1.0001, 0.01), 2)
    best = min((expected_cost(scores, same, w, lo, hi, costs), -hi, lo, hi) for lo in grid for hi in grid if lo <= hi)
    return best[2], best[3]


def auc(scores, same):
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    y = same[order]
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-kind", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("results/decision"))
    args = ap.parse_args()

    pairs = build_pairs(args.per_kind, args.seed)
    parts = {s: [p for p in pairs if p["split"] == s] for s in ("dev", "test")}
    same = {s: np.array([p["same"] for p in v]) for s, v in parts.items()}
    scores = {m: {s: np.array([f(p["a"], p["b"]) for p in v]) for s, v in parts.items()} for m, f in METHODS.items()}

    res = {"settings": {"per_kind": args.per_kind, "seed": args.seed, "costs": COSTS, "different_rate": DIFFERENT_RATE, "mix": MIX},
           "methods": {}, "sensitivity": []}
    for m in METHODS:
        lo, hi = best_cutoffs(scores[m]["dev"], same["dev"], weights(parts["dev"], DIFFERENT_RATE), COSTS)
        t, y = scores[m]["test"], same["test"]
        w = weights(parts["test"], DIFFERENT_RATE)
        kinds = np.array([p["kind"] for p in parts["test"]])
        by_kind = {}
        for k in SAME + DIFFERENT:
            x = t[kinds == k]
            wrong = int((x < lo).sum() if k in SAME else (x >= hi).sum())
            by_kind[k] = {"n": len(x), "approve": float((x >= hi).mean()), "review": float(((x >= lo) & (x < hi)).mean()),
                          "reject": float((x < lo).mean()), "wrong": wrong, "wrong_ci95": [round(c, 4) for c in wilson(wrong, len(x))]}
        res["methods"][m] = {
            "reject_below": float(lo), "approve_from": float(hi), "auc_test": auc(t, y),
            "cost_per_application": expected_cost(t, y, w, lo, hi, COSTS),
            "review_rate_same_person": float(w[y & (t >= lo) & (t < hi)].sum() / w[y].sum()),
            "wrong_reject_rate": float(w[y & (t < lo)].sum() / w[y].sum()),
            "wrong_approve_rate": float(w[~y & (t >= hi)].sum() / w[~y].sum()),
            "by_kind": by_kind,
        }
    for fa in (50.0, 200.0, 500.0):
        for rate in (0.01, 0.02, 0.05):
            c = dict(COSTS, false_approve=fa)
            lo, hi = best_cutoffs(scores["name_matcher"]["dev"], same["dev"], weights(parts["dev"], rate), c)
            res["sensitivity"].append({"false_approve_cost": fa, "different_rate": rate, "reject_below": float(lo), "approve_from": float(hi)})

    L = ["# Name matching: cut-offs and test results", "",
         f"{len(parts['test']):,} test pairs ({args.per_kind} per kind); cut-offs chosen on {len(parts['dev']):,} separate dev pairs. "
         "Names are synthetic (Faker) plus hand-compiled lists of real spelling variants and look-alikes.", "",
         f"Assumed costs: review {COSTS['review']:g}, wrong approval {COSTS['false_approve']:g}, wrong rejection {COSTS['false_reject']:g}; "
         f"{DIFFERENT_RATE:.0%} of document pairs belong to different people.", "",
         "| Method | AUC | Reject below | Approve from | Same person sent to review | Same person rejected | Different people approved | Cost per application |",
         "|---|---|---|---|---|---|---|---|"]
    for m, r in res["methods"].items():
        L.append(f"| {m} | {r['auc_test']:.3f} | {r['reject_below']:.2f} | {r['approve_from']:.2f} | {r['review_rate_same_person']:.1%} | "
                 f"{r['wrong_reject_rate']:.2%} | {r['wrong_approve_rate']:.1%} | {r['cost_per_application']:.3f} |")
    L += ["", "Rates are weighted by the assumed mix of name variations. AUC counts every kind equally.", "", "## The name matcher, by kind of pair", "",
          "| Kind | Truth | Approve | Review | Reject |", "|---|---|---|---|---|"]
    for k, b in res["methods"]["name_matcher"]["by_kind"].items():
        L.append(f"| {k.replace('_', ' ')} | {'same' if k in SAME else 'different'} | {b['approve']:.1%} | {b['review']:.1%} | {b['reject']:.1%} |")
    L += ["", "## How the cut-offs move with the assumptions", "", "| Cost of a wrong approval | Different-people rate | Reject below | Approve from |", "|---|---|---|---|"]
    L += [f"| {s['false_approve_cost']:g} | {s['different_rate']:.0%} | {s['reject_below']:.2f} | {s['approve_from']:.2f} |" for s in res["sensitivity"]]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "name_matching.json").write_text(json.dumps(res, indent=2))
    (args.out / "name_matching.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
