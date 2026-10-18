"""Append-only event log: the audit trail of every decision a policy makes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


class EventLog:
    def __init__(self) -> None:
        self._events: List[Dict[str, Any]] = []

    def add(self, step: int, frac: float, state: str, kind: str, **payload: Any) -> Dict[str, Any]:
        event = {"step": int(step), "frac": round(float(frac), 4), "state": state, "kind": kind, **payload}
        self._events.append(event)
        return event

    def as_dicts(self) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events]

    def of_kind(self, kind: str) -> List[Dict[str, Any]]:
        return [dict(e) for e in self._events if e["kind"] == kind]

    def __len__(self) -> int:
        return len(self._events)

    def dump_jsonl(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for e in self._events:
                f.write(json.dumps(e, default=_jsonable) + "\n")


def _jsonable(o: Any) -> Any:
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f"not JSON serializable: {type(o)}")
