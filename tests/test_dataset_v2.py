"""Tests for the text-extraction dataset builder (src/training/dataset.py)."""

import json

import pytest

pytest.importorskip("faker")

from src.training import dataset as ds  # noqa: E402

SMALL = dict(train_docs=40, valid_docs=8, test_seen_docs=8, test_unseen_docs=12, noise_docs=8)


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_name_pools_are_disjoint():
    pools = ds.name_pools(seed=42)
    for key in ("male", "female", "last"):
        train, held = set(pools["train"][key]), set(pools["heldout"][key])
        assert train and held
        assert not train & held


def test_build_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ds.build_dataset(a, seed=7, **SMALL)
    ds.build_dataset(b, seed=7, **SMALL)
    for f in sorted(a.glob("*.jsonl")):
        assert f.read_bytes() == (b / f.name).read_bytes(), f.name


def test_split_sizes(tmp_path):
    counts = ds.build_dataset(tmp_path, seed=1, **SMALL)
    assert counts["train"] == 2 * SMALL["train_docs"]  # full extraction + one single-field row per doc
    assert counts["valid"] == SMALL["valid_docs"]
    assert counts["test_unseen"] == SMALL["test_unseen_docs"]
    for level in ("00", "04", "08", "12"):
        assert counts[f"test_noise_{level}"] == SMALL["noise_docs"]


def test_eval_rows_use_the_inference_question_and_carry_gold(tmp_path):
    ds.build_dataset(tmp_path, seed=3, **SMALL)
    for row in _read(tmp_path / "test_unseen.jsonl"):
        assert row["messages"][1]["content"].endswith(f"Question: {ds.EXTRACTION_QUESTION}")
        assert set(row["gold"]) == set(ds.EXTRACTION_FIELDS)
        assert json.loads(row["messages"][2]["content"]) == row["gold"]
        assert row["meta"]["name_pool"] == "heldout"


def test_unseen_names_come_only_from_the_heldout_pool(tmp_path):
    ds.build_dataset(tmp_path, seed=5, **SMALL)
    pools = ds.name_pools(seed=5)
    held_first = set(pools["heldout"]["male"]) | set(pools["heldout"]["female"])
    train_first = set(pools["train"]["male"]) | set(pools["train"]["female"])
    for row in _read(tmp_path / "test_unseen.jsonl"):
        first, last = row["gold"]["name"].split(" ", 1)
        assert first in held_first and last in pools["heldout"]["last"]
    for row in _read(tmp_path / "test_seen.jsonl"):
        first, last = row["gold"]["name"].split(" ", 1)
        assert first in train_first and last in pools["train"]["last"]


def test_zero_noise_split_is_clean(tmp_path):
    ds.build_dataset(tmp_path, seed=11, **SMALL)
    for row in _read(tmp_path / "test_noise_00.jsonl"):
        user = row["messages"][1]["content"]
        assert row["gold"]["dob"] in user
        assert row["gold"]["doc_number"] in user


def test_training_prompt_matches_inference_prompt():
    from src.document import ocr_llm_extractor as ex

    assert ds.SYSTEM_PROMPT == ex._SYSTEM_PROMPT
    assert ds.EXTRACTION_QUESTION == ex._EXTRACTION_QUESTION


def test_schema_prompt_names_every_field_and_doc_type():
    for field in ds.EXTRACTION_FIELDS:
        assert f'"{field}"' in ds.SCHEMA_SYSTEM_PROMPT
    for label in ds.DOC_TYPES.values():
        assert f'"{label}"' in ds.SCHEMA_SYSTEM_PROMPT
    assert ds.SCHEMA_SYSTEM_PROMPT.startswith(ds.SYSTEM_PROMPT)


def test_with_schema_prompt_only_swaps_the_system_message():
    row = ds.format_row("NAME RAVI SHARMA", ds.EXTRACTION_QUESTION, {"name": "Ravi Sharma"})
    convo = row["messages"][:-1]
    swapped = ds.with_schema_prompt(convo)
    assert swapped[0] == {"role": "system", "content": ds.SCHEMA_SYSTEM_PROMPT}
    assert swapped[1:] == convo[1:]
    assert convo[0]["content"] == ds.SYSTEM_PROMPT  # the input is not modified


def test_schema_prompt_never_reaches_training_rows(tmp_path):
    ds.build_dataset(tmp_path, seed=3, **SMALL)
    for row in _read(tmp_path / "train.jsonl"):
        assert row["messages"][0]["content"] == ds.SYSTEM_PROMPT


def test_document_numbers_satisfy_the_decision_rules(tmp_path):
    from src.decision.id_numbers import doc_kind, normalise_number, number_problem

    ds.build_dataset(tmp_path, seed=13, **SMALL)
    for row in _read(tmp_path / "test_unseen.jsonl"):
        gold = row["gold"]
        assert number_problem(doc_kind(gold["doc_type"]), normalise_number(gold["doc_number"]), gold["name"]) is None
