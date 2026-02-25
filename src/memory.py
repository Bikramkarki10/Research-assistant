from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass
class MemoryMessage:
    role: str
    content: str
    timestamp: datetime


class SessionMemory:
    def __init__(self, max_history: int) -> None:
        self._max_history = max_history
        self._store: dict[str, deque[MemoryMessage]] = {}

    def append(self, session_id: str, role: str, content: str) -> None:
        history = self._store.setdefault(session_id, deque(maxlen=self._max_history))
        history.append(
            MemoryMessage(role=role, content=content, timestamp=datetime.now(timezone.utc))
        )

    def get_history(self, session_id: str) -> list[MemoryMessage]:
        return list(self._store.get(session_id, deque()))
