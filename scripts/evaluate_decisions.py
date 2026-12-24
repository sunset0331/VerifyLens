"""Compare the old approval rule with the decision engine on simulated applications.

Usage (from the repo root):
    python scripts/evaluate_decisions.py            # writes results/decision/decisions.{json,md}

Each application is an Aadhaar card and a PAN card for one synthetic person, in
which at most one thing is wrong. The old rule approved when a name and a number
were read and the face matched.

What this does and does not show: it measures the decision rules, given what was
read from the documents. Reading accuracy and face matching are separate
evaluations, so every application here has a matching face. The rules are
deterministic, so most catch rates follow from their definition; the informative
numbers are the ones below 100 % and the share of genuine applicants sent to review.
"""

import argparse
import json
import random
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.decision import id_numbers as ids  # noqa: E402
from src.decision.engine import APPROVED, REJECTED, REVIEW, FaceSignal, decide  # noqa: E402
from src.decision.name_pairs import LOOK_ALIKES, build_pairs  # noqa: E402
from src.training.scoring import wilson  # noqa: E402

TODAY = date(2026, 12, 16)
FACE = FaceSignal(True, 0.9)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def old_rule(docs):
    return APPROVED if docs[0]["name"] and docs[0]["doc_number"] else REVIEW


def dob(rng, low=19, high=75):
    return (TODAY - timedelta(days=rng.randint(low * 366, high * 365))).strftime("%d/%m/%Y")


def person(rng, names):
    a, b = rng.choice(names)
    first_surname = b.split()[-1]
    born = dob(rng)
    return [
        {"name": a, "dob": born, "doc_number": ids.make_aadhaar(rng), "doc_type": "Aadhaar Card", "gender": rng.choice(["Male", "Female"])},
        {"name": b, "dob": born, "doc_number": ids.make_pan(rng, first_surname), "doc_type": "PAN Card", "gender": None},
    ]


def one_wrong_digit(rng, text):
    spots = [i for i, c in enumerate(text) if c.isdigit()]
    i = rng.choice(spots)
    return text[:i] + rng.choice([d for d in "0123456789" if d != text[i]]) + text[i + 1:]


def scenarios(names):
    """name -> (is the applicant genuine, function that edits the two documents)"""
    plain = [(f"{f} {l}", f"{f} {l}") for f, l in names["parts"]]

    def genuine(rng):
        return person(rng, plain)

    def edit(fn):
        def make(rng):
            docs = person(rng, plain)
            fn(rng, docs)
            return docs
        return make

    def made_up_aadhaar(rng, d):
        d[0]["doc_number"] = str(rng.randint(2, 9)) + "".join(rng.choices("0123456789", k=11))

    def made_up_pan(rng, d):
        d[1]["doc_number"] = "".join(rng.choices(LETTERS, k=5)) + "".join(rng.choices("0123456789", k=4)) + rng.choice(LETTERS)

    def borrowed_pan(rng, d):
        d[1]["doc_number"] = ids.make_pan(rng, rng.choice(names["parts"])[1])

    def other_person(rng, d):
        f, l = rng.choice(names["parts"])
        d[1].update(name=f"{f} {l}", dob=dob(rng), doc_number=ids.make_pan(rng, l))

    def relative(rng, d):
        surname = d[0]["name"].split()[-1]
        d[1].update(name=f"{rng.choice(names['parts'])[0]} {surname}", dob=dob(rng), doc_number=ids.make_pan(rng, surname))

    def look_alike(rng, d):
        x, y = rng.sample(rng.choice(LOOK_ALIKES).split(), 2)
        surname = d[0]["name"].split()[-1]
        d[0]["name"] = f"{x} {surname}"
        d[1].update(name=f"{y} {surname}", dob=dob(rng), doc_number=ids.make_pan(rng, surname))

    def edited_dob(rng, d):
        d[0]["dob"] = dob(rng)

    def under_age(rng, d):
        born = dob(rng, low=10, high=17)
        d[0]["dob"] = d[1]["dob"] = born

    def misread_digit(rng, d):
        i = rng.randint(0, 1)
        d[i]["doc_number"] = one_wrong_digit(rng, d[i]["doc_number"])

    def look_alike_characters(rng, d):
        swap = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}
        d[0]["doc_number"] = "".join(swap.get(c, c) if rng.random() < 0.3 else c for c in d[0]["doc_number"])

    return {
        "Genuine, read correctly": (True, genuine),
        "Genuine, name written differently on the two documents": (True, lambda rng: person(rng, names["variants"])),
        "Genuine, letters read for digits (O for 0)": (True, edit(look_alike_characters)),
        "Genuine, one digit misread": (True, edit(misread_digit)),
        "Made-up Aadhaar number": (False, edit(made_up_aadhaar)),
        "Made-up PAN": (False, edit(made_up_pan)),
        "PAN number borrowed from someone else": (False, edit(borrowed_pan)),
        "Second document belongs to a stranger": (False, edit(other_person)),
        "Second document belongs to a relative": (False, edit(relative)),
        "Second document belongs to a look-alike name": (False, edit(look_alike)),
        "Date of birth edited on one document": (False, edit(edited_dob)),
        "Applicant under 18": (False, edit(under_age)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=2000, help="Applications per scenario")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("results/decision"))
    args = ap.parse_args()

    # Names from the test half of the pair set, which played no part in choosing the cut-offs.
    test = [p for p in build_pairs(400) if p["split"] == "test"]
    names = {
        "parts": [tuple(p["a"].split()) for p in test if p["kind"] == "identical"],
        "variants": [(p["a"], p["b"]) for p in test if p["same"] and p["kind"] not in ("identical", "one_ocr_error", "reordered")],
    }
    rng = random.Random(args.seed)
    res = {"n_per_scenario": args.n, "seed": args.seed, "scenarios": {}}
    L = ["# Decision rules on simulated applications", "",
         f"{args.n:,} applications per row, each an Aadhaar card plus a PAN card with a matching face. "
         "Old rule: approve if a name and number were read and the face matched.", "",
         "| Application | Old rule approves | New: approve | New: review | New: reject | Should be |", "|---|---|---|---|---|---|"]
    for label, (is_genuine, make) in scenarios(names).items():
        new, old, codes = Counter(), 0, Counter()
        for _ in range(args.n):
            docs = make(rng)
            d = decide(docs, FACE, today=TODAY)
            new[d.verdict] += 1
            codes.update(r.code for r in d.reasons)
            old += old_rule(docs) == APPROVED
        wrong = args.n - new[APPROVED] if is_genuine else new[APPROVED]
        res["scenarios"][label] = {"genuine": is_genuine, "old_approve": old / args.n, **{v: new[v] / args.n for v in (APPROVED, REVIEW, REJECTED)},
                                   "not_ideal": wrong, "not_ideal_ci95": [round(c, 4) for c in wilson(wrong, args.n)],
                                   "top_reasons": dict(codes.most_common(4))}
        L.append(f"| {label} | {old / args.n:.0%} | {new[APPROVED] / args.n:.1%} | {new[REVIEW] / args.n:.1%} | {new[REJECTED] / args.n:.1%} | "
                 f"{'approved' if is_genuine else 'stopped'} |")
    L += ["", "The rules see only what was read. A fraudster using a real person's matching pair of documents passes them; that case needs the face check."]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "decisions.json").write_text(json.dumps(res, indent=2))
    (args.out / "decisions.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
