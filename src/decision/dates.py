"""Date-of-birth parsing and age."""

from __future__ import annotations

import re
from datetime import date
from typing import Optional

_DMY = re.compile(r"^\s*(\d{1,2})\s*[/\-. ]\s*(\d{1,2})\s*[/\-. ]\s*(\d{4})\s*$")
_YMD = re.compile(r"^\s*(\d{4})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*$")


def parse_dob(text: Optional[str]) -> Optional[date]:
    """Day-first dates as printed on Indian documents, or ISO; None if not a real date."""
    m = _DMY.match(text or "")
    if m:
        d, mth, y = map(int, m.groups())
    else:
        m = _YMD.match(text or "")
        if not m:
            return None
        y, mth, d = map(int, m.groups())
    try:
        return date(y, mth, d)
    except ValueError:
        return None


def age_on(dob: date, today: date) -> int:
    return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
