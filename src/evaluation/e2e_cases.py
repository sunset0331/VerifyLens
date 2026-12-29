"""
src/evaluation/e2e_cases.py
---------------------------
Applications for the end-to-end test: rendered ID cards, real face photos, known answers.

Each application is what a user uploads: an Aadhaar card, a PAN card and a selfie.
The identities are synthetic (names from the held-out pool the extractor never saw
in training, ID numbers that pass their format and check-digit rules). The faces
come from LFW (Labeled Faces in the Wild), a public research set of face photos, so
the face comparison runs on real faces. Every card says SPECIMEN: no real document
is copied, and nothing here is anyone's real identity.

Kinds of application, and what each one tests:

  genuine        everything belongs to one person
  face_impostor  the selfie shows someone else
  name_mismatch  the PAN card carries another person's name
  bad_checksum   one digit of the Aadhaar number is changed, so its check digit fails
  underage       both cards give a date of birth under 18

The expected verdict is what the decision engine returns on the true fields, with a
clear face result (0.9 for the same person, 0.1 for someone else). Any difference
in the end-to-end run is therefore caused by reading the images.

Usage:
    python -m src.evaluation.e2e_cases --faces <lfw-deepfunneled folder> --out <dir> [--size smoke]
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from src.decision import id_numbers as ids
from src.decision.engine import FaceSignal, decide
from src.training.dataset import DOC_TYPES, name_pools

KINDS = ("genuine", "face_impostor", "name_mismatch", "bad_checksum", "underage")
SIZES = {
    "full": {"genuine": 60, "face_impostor": 20, "name_mismatch": 15, "bad_checksum": 15, "underage": 10},
    "smoke": {kind: 1 for kind in KINDS},
}
SAME_FACE, OTHER_FACE = 0.9, 0.1
CARD = (1000, 630)
INK, GREY = (25, 25, 25), (90, 90, 90)


def _font(size: int) -> ImageFont.ImageFont:
    # Pillow's built-in scalable font: the same glyphs on every machine, no system fonts.
    return ImageFont.load_default(size=size)


# ── People ───────────────────────────────────────────────────────────────────

def _dob(rng: random.Random, today: date, low: int, high: int) -> str:
    return (today - timedelta(days=rng.randint(low * 366, high * 365))).strftime("%d/%m/%Y")


def make_person(rng: random.Random, pool: Dict[str, List[str]], today: date, minor: bool = False) -> Dict[str, str]:
    gender = rng.choice(["Male", "Female"])
    first = rng.choice(pool["male" if gender == "Male" else "female"])
    surname = rng.choice(pool["last"])
    return {
        "name": f"{first} {surname}",
        "surname": surname,
        "father_name": f"{rng.choice(pool['male'])} {rng.choice(pool['last'])}",
        "gender": gender,
        "dob": _dob(rng, today, 12, 16) if minor else _dob(rng, today, 19, 70),
    }


def aadhaar_fields(person: Dict[str, str], rng: random.Random) -> Dict[str, Optional[str]]:
    return {"name": person["name"], "dob": person["dob"], "doc_number": ids.make_aadhaar(rng),
            "doc_type": DOC_TYPES["aadhaar"], "gender": person["gender"]}


def pan_fields(person: Dict[str, str], rng: random.Random) -> Dict[str, Optional[str]]:
    return {"name": person["name"], "dob": person["dob"], "doc_number": ids.make_pan(rng, person["surname"]),
            "doc_type": DOC_TYPES["pan"], "gender": None, "father_name": person["father_name"]}


def break_check_digit(number: str, rng: random.Random) -> str:
    """Change one digit after the first, so the format holds and only the Verhoeff check fails."""
    spots = [i for i, c in enumerate(number) if c.isdigit()][1:]
    i = rng.choice(spots)
    return number[:i] + rng.choice([d for d in "0123456789" if d != number[i]]) + number[i + 1:]


# ── Faces ────────────────────────────────────────────────────────────────────

def face_people(faces_dir: Path) -> List[List[Path]]:
    """LFW people with at least two photos, each as a sorted list of photo paths."""
    people = []
    for folder in sorted(p for p in faces_dir.iterdir() if p.is_dir()):
        photos = sorted(folder.glob("*.jpg"))
        if len(photos) >= 2:
            people.append(photos)
    return people


def id_photo(path: Path) -> Image.Image:
    """Head-and-shoulders crop of a 250x250 LFW photo, sized for the card."""
    img = Image.open(path).convert("RGB")
    return img.crop((55, 35, 195, 215)).resize((200, 257))


def selfie(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((480, 480))


# ── Cards ────────────────────────────────────────────────────────────────────

def _card(header: Tuple[int, int, int], background: Tuple[int, int, int]) -> Tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", CARD, background)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, CARD[0], 90], fill=header)
    draw.rectangle([0, CARD[1] - 44, CARD[0], CARD[1]], fill=header)
    draw.text((CARD[0] // 2, CARD[1] - 22), "SPECIMEN - SYNTHETIC TEST CARD", font=_font(22), fill="white", anchor="mm")
    return img, draw


def render_aadhaar(fields: Dict, photo: Image.Image) -> Image.Image:
    img, draw = _card((99, 40, 138), (255, 246, 222))
    draw.text((40, 45), "Government of India", font=_font(40), fill="white", anchor="lm")
    img.paste(photo, (40, 130))
    draw.text((280, 160), fields["name"], font=_font(40), fill=INK)
    draw.text((280, 230), f"DOB: {fields['dob']}", font=_font(34), fill=INK)
    draw.text((280, 290), fields["gender"], font=_font(34), fill=INK)
    draw.text((CARD[0] // 2 + 100, 500), fields["doc_number"], font=_font(56), fill=INK, anchor="mm")
    return img


def render_pan(fields: Dict, photo: Image.Image) -> Image.Image:
    img, draw = _card((10, 60, 130), (236, 244, 252))
    draw.text((30, 45), "INCOME TAX DEPARTMENT", font=_font(34), fill="white", anchor="lm")
    draw.text((CARD[0] - 30, 45), "GOVT. OF INDIA", font=_font(34), fill="white", anchor="rm")
    draw.text((40, 120), "Permanent Account Number Card", font=_font(28), fill=GREY)
    draw.text((40, 160), fields["doc_number"], font=_font(48), fill=INK)
    for i, (label, value) in enumerate((("Name", fields["name"]), ("Father's Name", fields["father_name"]),
                                        ("Date of Birth", fields["dob"]))):
        y = 250 + i * 95
        draw.text((40, y), label, font=_font(24), fill=GREY)
        draw.text((40, y + 32), value, font=_font(36), fill=INK)
    img.paste(photo, (CARD[0] - 250, 150))
    return img


def as_photographed(card: Image.Image, rng: random.Random) -> Image.Image:
    """A card as a phone sees it: on a table, slightly turned, a little soft and unevenly lit."""
    table = Image.new("RGB", (CARD[0] + 160, CARD[1] + 160), tuple(rng.randint(70, 120) for _ in range(3)))
    turned = card.rotate(rng.uniform(-2.5, 2.5), resample=Image.BICUBIC, expand=True, fillcolor=table.getpixel((0, 0)))
    table.paste(turned, ((table.width - turned.width) // 2 + rng.randint(-30, 30),
                         (table.height - turned.height) // 2 + rng.randint(-30, 30)))
    table = ImageEnhance.Brightness(table).enhance(rng.uniform(0.85, 1.1))
    return table.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))


# ── Applications ─────────────────────────────────────────────────────────────

def build(faces_dir: Path, out: Path, size: str = "full", seed: int = 7, today: Optional[date] = None) -> List[Dict]:
    """Write the images and cases.jsonl into `out`; return the cases."""
    today = today or date.today()
    rng = random.Random(seed)
    pool = name_pools(42)["heldout"]  # 42: the seed the training set is built with
    people = face_people(faces_dir)
    counts = SIZES[size]
    needed = sum(counts.values()) * 2
    if len(people) < needed:
        raise SystemExit(f"need {needed} people with two photos in {faces_dir}, found {len(people)}")
    faces = rng.sample(people, needed)  # every application gets its own people
    (out / "images").mkdir(parents=True, exist_ok=True)

    cases = []
    for kind in KINDS:
        for _ in range(counts[kind]):
            n = len(cases)
            face, other = faces[2 * n], faces[2 * n + 1]
            person = make_person(rng, pool, today, minor=kind == "underage")
            aadhaar, pan = aadhaar_fields(person, rng), pan_fields(person, rng)
            if kind == "name_mismatch":
                stranger = make_person(rng, pool, today)
                pan = {**pan_fields(stranger, rng), "dob": person["dob"]}  # only the name differs
            if kind == "bad_checksum":
                aadhaar["doc_number"] = break_check_digit(aadhaar["doc_number"], rng)
            selfie_photo = other[0] if kind == "face_impostor" else face[1]

            cid = f"{n:04d}_{kind}"
            photo = id_photo(face[0])
            files = {}
            for doc_kind, fields, render in (("aadhaar", aadhaar, render_aadhaar), ("pan", pan, render_pan)):
                files[doc_kind] = f"images/{cid}_{doc_kind}.jpg"
                as_photographed(render(fields, photo), rng).save(out / files[doc_kind], "JPEG", quality=85)
            files["selfie"] = f"images/{cid}_selfie.jpg"
            selfie(selfie_photo).save(out / files["selfie"], "JPEG", quality=85)

            order = ["aadhaar", "pan"] if rng.random() < 0.5 else ["pan", "aadhaar"]
            gold = {"aadhaar": aadhaar, "pan": pan}
            face_score = OTHER_FACE if kind == "face_impostor" else SAME_FACE
            expected = decide([gold[k] for k in order], FaceSignal(True, face_score), today=today)
            cases.append({
                "id": cid,
                "kind": kind,
                "order": order,  # which card is sent as id_image (first) and second_id_image
                "files": files,
                "gold": gold,
                "expected_verdict": expected.verdict,
                "expected_reasons": sorted({r.code for r in expected.reasons}),
                "faces": {"card": face[0].parent.name, "selfie": selfie_photo.parent.name},
            })

    with open(out / "cases.jsonl", "w") as f:
        for case in cases:
            f.write(json.dumps(case) + "\n")
    with open(out / "manifest.json", "w") as f:
        json.dump({"size": size, "seed": seed, "built_on": today.isoformat(), "counts": counts,
                   "face_people_available": len(people)}, f, indent=2)
    return cases


def cards_in_turns(cases: List[Dict], n: int) -> List[Tuple[Dict, str]]:
    """The first n cards (case, "aadhaar" or "pan"), taking cases in turn from each kind,
    so every kind of application is represented however few cards are asked for."""
    by_kind: Dict[str, List[Dict]] = {}
    for case in cases:
        by_kind.setdefault(case["kind"], []).append(case)
    turns = [c for group in zip(*by_kind.values()) for c in group]
    rest = [c for c in cases if c not in turns]
    return [(case, kind) for case in turns + rest for kind in ("aadhaar", "pan")][:n]


def load_cases(folder: Path) -> List[Dict]:
    return [json.loads(line) for line in (folder / "cases.jsonl").read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--faces", type=Path, required=True, help="LFW folder with one sub-folder per person")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=sorted(SIZES), default="full")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    cases = build(args.faces, args.out, args.size, args.seed)
    print(f"wrote {len(cases)} applications to {args.out}")


if __name__ == "__main__":
    main()
