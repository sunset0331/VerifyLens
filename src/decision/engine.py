"""
The KYC decision: turns extracted fields and the face result into
APPROVED / MANUAL_REVIEW / REJECTED with reason codes.

    any REJECT reason   -> REJECTED
    any REVIEW reason   -> MANUAL_REVIEW
    otherwise           -> APPROVED

All rules are deterministic and need no model, so a decision can be replayed
from its inputs and explained line by line.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.decision.dates import age_on, parse_dob
from src.decision.id_numbers import doc_kind, number_problem, repair_number
from src.decision.name_match import name_similarity
from src.decision.reasons import Reason, Severity, reason
from src.decision.text_check import text_problems

APPROVED, REVIEW, REJECTED = "APPROVED", "MANUAL_REVIEW", "REJECTED"


@dataclass(frozen=True)
class Policy:
    """Decision thresholds. Change `version` whenever a value changes: it is logged with every decision."""

    version: str = "2026-12-21"
    min_age: int = 18
    max_age: int = 120
    # From scripts/evaluate_name_matching.py (results/decision/name_matching.md).
    name_approve_from: float = 0.83
    name_reject_below: float = 0.40
    # Provisional: face scores have not been evaluated yet. Below face_reject_below the
    # faces are treated as different people; between the two a person decides.
    face_approve_from: float = 0.65
    face_reject_below: float = 0.45


@dataclass(frozen=True)
class FaceSignal:
    detected: bool
    score: Optional[float] = None


@dataclass
class Decision:
    verdict: str
    reasons: List[Reason]
    checks: Dict[str, Any] = field(default_factory=dict)
    policy_version: str = ""
    decision_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def audit_record(self) -> Dict[str, Any]:
        """What is logged: codes and scores, never names, numbers, dates of birth or images."""
        return {
            "decision_id": self.decision_id,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "policy_version": self.policy_version,
            "verdict": self.verdict,
            "reasons": [{"code": r.code, "severity": r.severity.value, "source": r.source} for r in self.reasons],
            "checks": self.checks,
        }


def _check_document(doc: Mapping[str, Optional[str]], source: str, policy: Policy, today: date):
    found: List[Reason] = []
    kind = doc_kind(doc.get("doc_type")) or doc_kind(doc.get("detected_type"))
    name, number = doc.get("name"), doc.get("doc_number")
    if not name:
        found.append(reason("NAME_MISSING", source))
    if not kind:
        found.append(reason("DOC_TYPE_UNKNOWN", source))
    if not number:
        found.append(reason("DOC_NUMBER_MISSING", source))
    elif kind:
        fixed, repaired = repair_number(number, kind)
        problem = number_problem(kind, fixed, name)
        if problem:
            found.append(reason(problem, source))
        elif repaired:
            found.append(reason("DOC_NUMBER_REPAIRED", source))

    # What was read must be printed on the document (only when its OCR text is known).
    if doc.get("ocr_text") is not None:
        found += [reason(code, source) for code in text_problems(doc, doc["ocr_text"])]

    dob, minor = None, False
    if not doc.get("dob"):
        found.append(reason("DOB_MISSING", source))
    else:
        dob = parse_dob(doc["dob"])
        if dob is None or dob > today or age_on(dob, today) > policy.max_age:
            found.append(reason("DOB_INVALID", source))
            dob = None
        elif age_on(dob, today) < policy.min_age:
            minor = True
    return found, kind, dob, minor


def decide(
    documents: Sequence[Mapping[str, Optional[str]]],
    face: FaceSignal,
    policy: Policy = Policy(),
    today: Optional[date] = None,
) -> Decision:
    """Decide on one applicant from one or two documents and the face comparison.

    Each document is a mapping with name, dob, doc_number, doc_type and gender, plus
    optionally detected_type (the image classifier's label, used if doc_type is missing)
    and ocr_text (the text the fields were read from, to check they are on the document).
    """
    if not 1 <= len(documents) <= 2:
        raise ValueError("one or two documents are required")
    today = today or date.today()
    reasons: List[Reason] = []
    checks: Dict[str, Any] = {"documents": len(documents)}
    kinds, dobs, minors = [], [], []
    for i, doc in enumerate(documents, start=1):
        found, kind, dob, minor = _check_document(doc, f"document_{i}", policy, today)
        reasons += found
        kinds.append(kind)
        dobs.append(dob)
        minors.append(minor)
    checks["document_types"] = kinds

    # One misread digit can make an adult look under age, so only two agreeing documents reject.
    if len(documents) == 2 and all(minors) and dobs[0] == dobs[1]:
        reasons.append(reason("UNDERAGE_CONFIRMED", "cross_document"))
    else:
        reasons += [reason("UNDERAGE", f"document_{i}") for i, m in enumerate(minors, start=1) if m]

    if len(documents) == 2:
        a, b = documents
        if kinds[0] and kinds[0] == kinds[1]:
            reasons.append(reason("SAME_DOCUMENT_TWICE", "cross_document"))
        similarity = name_similarity(a.get("name"), b.get("name"))
        checks["name_similarity"] = similarity
        if similarity is not None and similarity < policy.name_reject_below:
            reasons.append(reason("NAME_MISMATCH", "cross_document"))
        elif similarity is not None and similarity < policy.name_approve_from:
            reasons.append(reason("NAME_DIFFERS", "cross_document"))
        if dobs[0] and dobs[1] and dobs[0] != dobs[1]:
            reasons.append(reason("DOB_MISMATCH", "cross_document"))
        genders = [(d.get("gender") or "").strip().casefold()[:1] for d in documents]
        if all(genders) and genders[0] != genders[1]:
            reasons.append(reason("GENDER_MISMATCH", "cross_document"))

    checks["face_score"] = face.score
    if not face.detected or face.score is None:
        reasons.append(reason("FACE_NOT_DETECTED", "face"))
    elif face.score < policy.face_reject_below:
        reasons.append(reason("FACE_MISMATCH", "face"))
    elif face.score < policy.face_approve_from:
        reasons.append(reason("FACE_UNCERTAIN", "face"))

    severities = {r.severity for r in reasons}
    verdict = REJECTED if Severity.REJECT in severities else REVIEW if Severity.REVIEW in severities else APPROVED
    return Decision(verdict=verdict, reasons=reasons, checks=checks, policy_version=policy.version)


def policy_settings(policy: Policy) -> Dict[str, Any]:
    return asdict(policy)
