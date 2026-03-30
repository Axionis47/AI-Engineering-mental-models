"""
Minimal structured logging and metrics.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class LogEvent:
    event: str
    timestamp: str
    fields: Dict[str, Any]


def log(event: str, **fields: Any) -> None:
    payload = LogEvent(
        event=event,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        fields=fields,
    )
    print(json.dumps(asdict(payload), ensure_ascii=False))


@dataclass
class Metrics:
    success: int = 0
    failure: int = 0
    tool_failures: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)
