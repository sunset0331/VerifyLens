"""
src/training/dataset.py
-----------------------
Builds the text dataset for fine-tuning the OCR-text -> JSON field extractor.

Each synthetic identity document (Aadhaar, PAN, passport, driving licence) is
rendered as the text an OCR engine would return, OCR-style noise is injected,
and the document is paired with a question whose answer is a JSON object.

Splits (all deterministic from --seed):

  train.jsonl          documents whose names come from the TRAIN name pool. Each
                       document gives two rows: the full-extraction question the
                       pipeline asks at inference, and one single-field question.
  valid.jsonl          new TRAIN-pool documents, full-extraction only. Used for
                       validation loss during training.
  test_seen.jsonl      new TRAIN-pool documents, full-extraction only.
  test_unseen.jsonl    documents whose first AND last names come from a pool held
                       out from training. This is the generalisation test.
  test_noise_XX.jsonl  held-out-pool documents at a fixed OCR noise rate of XX %
                       (no clean documents mixed in), for an accuracy-vs-noise curve.

The inference pipeline (src/document/ocr_llm_extractor.py) always asks
EXTRACTION_QUESTION, so every evaluation split uses it. Evaluation rows carry
`gold` (the true field values) and `meta` (doc type, noise rate, name pool)
next to `messages`; the trainer reads only `messages`.

Usage:
    python -m src.training.dataset --output data/v2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from faker import Faker

# ── Prompts (must match src/document/ocr_llm_extractor.py; a unit test checks) ──

SYSTEM_PROMPT = (
    "You are a document intelligence assistant specializing in Indian identity documents. "
    "You will receive the OCR-extracted text from an identity document and a question. "
    "Respond ONLY with a valid JSON object containing the requested field(s). "
    'Example: {"name": "Ravi Sharma"} or {"dob": "23/04/1990"}. '
    "If a field is not found in the text, use null as the value."
)

EXTRACTION_QUESTION = "Extract all key fields from this document as JSON."
EXTRACTION_FIELDS = ("name", "dob", "doc_number", "doc_type")

DOC_TYPES = {
    "aadhaar": "Aadhaar Card",
    "pan": "PAN Card",
    "passport": "Passport",
    "driving_license": "Driving License",
}

# ── Evaluation-only baseline (never used in training) ──
# The training prompt does not name the output keys: the fine-tuned model learns them. A base model given the same
# prompt invents its own keys ("dateOfBirth", "aadharNumber"), which no scorer accepts. To test whether fine-tuning
# beats simply telling the base model the schema, the evaluation also runs it with this prompt.
SCHEMA_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + ' Return exactly these keys: "name" (the full name as printed), "dob" (date of birth as DD/MM/YYYY), '
    '"doc_number" (the document number as printed) and "doc_type" (one of '
    + ", ".join(f'"{v}"' for v in DOC_TYPES.values())
    + ")."
)


def with_schema_prompt(messages: List[Dict]) -> List[Dict]:
    """The same conversation with the system prompt replaced by SCHEMA_SYSTEM_PROMPT."""
    return [{"role": "system", "content": SCHEMA_SYSTEM_PROMPT}] + [m for m in messages if m["role"] != "system"]

GENDER_OPTIONS = ["Male", "Female", "Other"]

OCR_TEMPLATES = {
    "aadhaar": (
        "Government of India | Unique Identification Authority of India | "
        "AADHAAR | {name} | DOB: {dob} | {gender} | "
        "{address} | {doc_number} | Download Date: 24/07/2025"
    ),
    "pan": (
        "INCOME TAX DEPARTMENT | GOVT. OF INDIA | PERMANENT ACCOUNT NUMBER | "
        "Name: {name} | Father's Name: {father_name} | "
        "Date of Birth: {dob} | {doc_number}"
    ),
    "passport": (
        "REPUBLIC OF INDIA | PASSPORT | Type: P | Country Code: IND | "
        "Surname: {surname} | Given Name: {given_name} | "
        "Nationality: Indian | Date of Birth: {dob} | Sex: {gender} | "
        "Place of Birth: {pob} | Date of Issue: {issue_date} | "
        "Date of Expiry: {expiry_date} | Passport No.: {doc_number}"
    ),
    "driving_license": (
        "MOTOR VEHICLES ACT | DRIVING LICENCE | "
        "Name: {name} | S/D/W of: {father_name} | DOB: {dob} | "
        "Address: {address} | DL No.: {doc_number} | "
        "Valid Till: {expiry_date} | Vehicle Class: LMV, MCWG"
    ),
}

# Single-field questions: (question, answer fields)
SINGLE_FIELD_QUESTIONS: List[Tuple[str, Tuple[str, ...]]] = [
    ("What is the name on this document?", ("name",)),
    ("Who does this ID belong to?", ("name",)),
    ("What is the date of birth?", ("dob",)),
    ("Extract the date of birth from this document.", ("dob",)),
    ("What is the document number?", ("doc_number",)),
    ("Extract the ID number from this document.", ("doc_number",)),
    ("What is the Aadhaar/PAN/Passport number shown?", ("doc_number",)),
    ("What type of identity document is this?", ("doc_type",)),
    ("Identify the document type.", ("doc_type",)),
    ("What is the gender of the person?", ("gender",)),
    ("Parse this identity document and return a structured JSON with name, dob, and document number.",
     ("name", "dob", "doc_number")),
]

_OCR_CONFUSIONS = {
    "0": "O", "O": "0",
    "1": "I", "I": "1", "l": "1",
    "S": "5", "5": "S",
    "B": "8", "8": "B",
    "Z": "2", "2": "Z",
    "A": "4",
}
_GARBAGE = "!@#$%^&*()_+-=[]{}|;:,.<>?~`"


# ── Name pools ───────────────────────────────────────────────────────────────

def name_pools(seed: int, holdout_frac: float = 0.2) -> Dict[str, Dict[str, List[str]]]:
    """Split Faker's en_IN first and last names into disjoint train / held-out pools.

    A held-out document draws its first name AND its surname from the held-out
    pool, so no part of its name appears in any training row.
    """
    from faker.providers.person.en_IN import Provider as PersonIN

    rng = random.Random(seed)
    pools: Dict[str, Dict[str, List[str]]] = {"train": {}, "heldout": {}}
    for key, names in (
        ("male", PersonIN.first_names_male),
        ("female", PersonIN.first_names_female),
        ("last", PersonIN.last_names),
    ):
        names = sorted(set(names))
        rng.shuffle(names)
        cut = int(round(len(names) * holdout_frac))
        pools["heldout"][key] = sorted(names[:cut])
        pools["train"][key] = sorted(names[cut:])
    return pools


# ── Field generators ─────────────────────────────────────────────────────────

def _aadhaar_number(rng: random.Random) -> str:
    return " ".join(str(rng.randint(1000, 9999)) for _ in range(3))


def _pan_number(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choices(letters, k=5)) + "".join(rng.choices("0123456789", k=4)) + rng.choice(letters)


def _passport_number(rng: random.Random) -> str:
    return rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + str(rng.randint(1000000, 9999999))


def _dl_number(rng: random.Random) -> str:
    state = rng.choice(["MH", "DL", "KA", "TN", "UP", "GJ", "RJ"])
    return f"{state}{rng.randint(10, 99)}{rng.randint(20180000, 20259999):08d}"


DOC_NUMBER_FN = {
    "aadhaar": _aadhaar_number,
    "pan": _pan_number,
    "passport": _passport_number,
    "driving_license": _dl_number,
}


def inject_ocr_noise(text: str, noise_prob: float, rng: random.Random, clean_prob: float = 0.2) -> str:
    """Simulate OCR errors: character confusions, drops, split words and garbage.

    With probability `clean_prob` the text is returned untouched (a clean scan).
    """
    if rng.random() < clean_prob:
        return text
    out = []
    for ch in text:
        if rng.random() < noise_prob:
            action = rng.choice(["confuse", "drop", "space", "garbage"])
            if action == "confuse" and ch in _OCR_CONFUSIONS:
                out.append(_OCR_CONFUSIONS[ch])
            elif action == "drop":
                continue
            elif action == "space":
                out.append(ch + " ")
            elif action == "garbage":
                out.append(rng.choice(_GARBAGE))
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def make_document(
    doc_type: str,
    pool: Dict[str, List[str]],
    rng: random.Random,
    fake: Faker,
    noise_prob: float,
    clean_prob: float,
) -> Dict:
    """One synthetic document: its true fields and its noisy OCR text."""
    gender = rng.choice(GENDER_OPTIONS)
    if gender == "Male":
        first = rng.choice(pool["male"])
    elif gender == "Female":
        first = rng.choice(pool["female"])
    else:
        first = rng.choice(pool["male"] + pool["female"])
    surname = rng.choice(pool["last"])
    father = f"{rng.choice(pool['male'])} {rng.choice(pool['last'])}"

    fields = {
        "name": f"{first} {surname}",
        "given_name": first,
        "surname": surname,
        "father_name": father,
        "dob": fake.date_of_birth(minimum_age=18, maximum_age=70).strftime("%d/%m/%Y"),
        "gender": gender,
        "address": fake.address().replace("\n", ", "),
        "doc_number": DOC_NUMBER_FN[doc_type](rng),
        "doc_type": DOC_TYPES[doc_type],
        "issue_date": fake.date_between(start_date="-10y", end_date="today").strftime("%d/%m/%Y"),
        "expiry_date": fake.date_between(start_date="today", end_date="+10y").strftime("%d/%m/%Y"),
        "pob": fake.city(),
    }
    clean_text = OCR_TEMPLATES[doc_type].format(**fields)
    return {
        "doc_kind": doc_type,
        "fields": fields,
        "ocr_text": inject_ocr_noise(clean_text, noise_prob, rng, clean_prob=clean_prob),
    }


def format_row(ocr_text: str, question: str, answer: Dict[str, Optional[str]]) -> Dict:
    """Chat-format row: system, user (OCR text + question), assistant (JSON answer)."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Document OCR text:\n{ocr_text}\n\nQuestion: {question}"},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
        ]
    }


def _answer(fields: Dict[str, str], keys: Sequence[str]) -> Dict[str, str]:
    return {k: fields[k] for k in keys}


def _eval_rows(docs: List[Dict], split: str, noise_prob: float, pool_name: str) -> List[Dict]:
    rows = []
    for i, doc in enumerate(docs):
        gold = _answer(doc["fields"], EXTRACTION_FIELDS)
        row = format_row(doc["ocr_text"], EXTRACTION_QUESTION, gold)
        row["gold"] = gold
        row["meta"] = {
            "id": f"{split}-{i:05d}",
            "split": split,
            "doc_kind": doc["doc_kind"],
            "noise_prob": noise_prob,
            "name_pool": pool_name,
        }
        rows.append(row)
    return rows


def build_dataset(
    output_dir: Path,
    seed: int = 42,
    train_docs: int = 2000,
    valid_docs: int = 200,
    test_seen_docs: int = 300,
    test_unseen_docs: int = 400,
    noise_docs: int = 300,
    noise_levels: Sequence[float] = (0.0, 0.04, 0.08, 0.12),
    train_noise: float = 0.04,
) -> Dict[str, int]:
    """Write every split to `output_dir` and return the row count of each."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    pools = name_pools(seed)
    kinds = list(DOC_TYPES)

    def docs(n: int, pool: str, noise: float, clean_prob: float) -> List[Dict]:
        return [make_document(kinds[i % len(kinds)], pools[pool], rng, fake, noise, clean_prob) for i in range(n)]

    splits: Dict[str, List[Dict]] = {}

    train_rows = []
    for doc in docs(train_docs, "train", train_noise, 0.2):
        train_rows.append(format_row(doc["ocr_text"], EXTRACTION_QUESTION, _answer(doc["fields"], EXTRACTION_FIELDS)))
        question, keys = rng.choice(SINGLE_FIELD_QUESTIONS)
        train_rows.append(format_row(doc["ocr_text"], question, _answer(doc["fields"], keys)))
    rng.shuffle(train_rows)
    splits["train"] = train_rows

    splits["valid"] = _eval_rows(docs(valid_docs, "train", train_noise, 0.2), "valid", train_noise, "train")
    splits["test_seen"] = _eval_rows(docs(test_seen_docs, "train", train_noise, 0.2), "test_seen", train_noise, "train")
    splits["test_unseen"] = _eval_rows(
        docs(test_unseen_docs, "heldout", train_noise, 0.2), "test_unseen", train_noise, "heldout"
    )
    for level in noise_levels:
        name = f"test_noise_{int(round(level * 100)):02d}"
        splits[name] = _eval_rows(docs(noise_docs, "heldout", level, 0.0), name, level, "heldout")

    counts = {}
    for name, rows in splits.items():
        with open(output_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = len(rows)

    manifest = {
        "seed": seed,
        "train_noise": train_noise,
        "noise_levels": list(noise_levels),
        "name_pool_sizes": {p: {k: len(v) for k, v in pools[p].items()} for p in pools},
        "rows": counts,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the VerifyLens text-extraction dataset.")
    parser.add_argument("--output", type=Path, default=Path("data/v2"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-docs", type=int, default=2000)
    parser.add_argument("--valid-docs", type=int, default=200)
    parser.add_argument("--test-seen-docs", type=int, default=300)
    parser.add_argument("--test-unseen-docs", type=int, default=400)
    parser.add_argument("--noise-docs", type=int, default=300)
    args = parser.parse_args()
    counts = build_dataset(
        args.output,
        seed=args.seed,
        train_docs=args.train_docs,
        valid_docs=args.valid_docs,
        test_seen_docs=args.test_seen_docs,
        test_unseen_docs=args.test_unseen_docs,
        noise_docs=args.noise_docs,
    )
    for name, n in counts.items():
        print(f"{name:<16} {n:>6} rows")
    print(f"written to {args.output}")


if __name__ == "__main__":
    main()
