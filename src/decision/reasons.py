"""
Reason codes for KYC decisions.

Every check reports a stable code, so a decision can be explained, counted and
audited. Messages never contain personal data (names, numbers, dates).

Severity is what the finding can do on its own:

  INFO     recorded, does not change the decision
  REVIEW   blocks automatic approval; a person decides
  REJECT   strong enough to reject automatically

A finding is REJECT only when a misread document could not explain it. An invalid
ID number is therefore REVIEW: OCR may have read one digit wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple


class Severity(str, Enum):
    INFO = "INFO"
    REVIEW = "REVIEW"
    REJECT = "REJECT"


CATALOGUE: Dict[str, Tuple[Severity, str]] = {
    # Reading the document
    "NAME_MISSING": (Severity.REVIEW, "The name could not be read."),
    "DOC_NUMBER_MISSING": (Severity.REVIEW, "The document number could not be read."),
    "DOC_TYPE_UNKNOWN": (Severity.REVIEW, "The document type is missing or not supported."),
    "DOC_NUMBER_REPAIRED": (Severity.INFO, "Look-alike characters in the document number were corrected (e.g. O to 0)."),
    "NAME_NOT_IN_TEXT": (Severity.REVIEW, "A word of the name read is not in the document's text; the reader may have changed it."),
    "DOB_NOT_IN_TEXT": (Severity.REVIEW, "The date of birth read is not in the document's text."),
    "NUMBER_NOT_IN_TEXT": (Severity.REVIEW, "The document number read is not in the document's text; the reader may have changed it."),
    # ID number rules
    "AADHAAR_FORMAT_INVALID": (Severity.REVIEW, "The Aadhaar number is not 12 digits starting with 2-9."),
    "AADHAAR_CHECKSUM_INVALID": (Severity.REVIEW, "The Aadhaar number fails its check digit."),
    "PAN_FORMAT_INVALID": (Severity.REVIEW, "The PAN does not have the form AAAAA9999A."),
    "PAN_NOT_INDIVIDUAL": (Severity.REVIEW, "The PAN belongs to an entity, not an individual (4th character is not P)."),
    "PAN_INITIAL_MISMATCH": (Severity.REVIEW, "The PAN's 5th character matches no part of the name."),
    "PASSPORT_FORMAT_INVALID": (Severity.REVIEW, "The passport number is not a letter followed by 7 digits."),
    "LICENCE_FORMAT_INVALID": (Severity.REVIEW, "The driving licence number does not match the 15-character format."),
    # Date of birth
    "DOB_MISSING": (Severity.REVIEW, "The date of birth could not be read."),
    "DOB_INVALID": (Severity.REVIEW, "The date of birth is not a real past date."),
    "UNDERAGE": (Severity.REVIEW, "The applicant is below the minimum age on one document."),
    "UNDERAGE_CONFIRMED": (Severity.REJECT, "Two documents agree the applicant is below the minimum age."),
    # Two documents
    "NAME_DIFFERS": (Severity.REVIEW, "The names on the two documents are similar but not a clear match."),
    "NAME_MISMATCH": (Severity.REJECT, "The names on the two documents belong to different people."),
    "DOB_MISMATCH": (Severity.REVIEW, "The dates of birth on the two documents differ."),
    "GENDER_MISMATCH": (Severity.REVIEW, "The gender on the two documents differs."),
    "SAME_DOCUMENT_TWICE": (Severity.REVIEW, "Both images show the same type of document."),
    # Face
    "FACE_NOT_DETECTED": (Severity.REVIEW, "No face was found in the document or the selfie."),
    "FACE_UNCERTAIN": (Severity.REVIEW, "The face similarity is in the uncertain range."),
    "FACE_MISMATCH": (Severity.REJECT, "The selfie does not match the document photo."),
    # System
    "SYSTEM_ERROR": (Severity.REVIEW, "Processing failed; a person must check this application."),
}


@dataclass(frozen=True)
class Reason:
    code: str
    severity: Severity
    message: str
    source: str = ""  # which input raised it, e.g. "document_1"

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code, "severity": self.severity.value, "message": self.message, "source": self.source}


def reason(code: str, source: str = "") -> Reason:
    severity, message = CATALOGUE[code]
    return Reason(code=code, severity=severity, message=message, source=source)
