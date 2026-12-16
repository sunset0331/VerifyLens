"""Append-only decision log (JSON lines). Records hold reason codes and scores, no personal data."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

_lock = threading.Lock()


def append(record: Dict[str, Any], path: Optional[str]) -> None:
    """Write one record; a falsy path turns logging off."""
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _lock, open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
