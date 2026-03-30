"""
cla/layers/memory.py
====================
Memory Layer (Chapter 9 — Supporting Layers)
Episodic + semantic memory with recency weighting and privacy-preserving expiry.
"""
from __future__ import annotations
import math, time, logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("cla.memory")


@dataclass
class MemoryEntry:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    session_id: str = ""
    importance: float = 0.5

    def age_seconds(self) -> float:
        return time.time() - self.timestamp

    def recency_weight(self, decay_s: float = 3600.0) -> float:
        return math.exp(-self.age_seconds() / max(decay_s, 1))


class MemoryLayer:
    """
    Multi-turn context management.

    Usage
    -----
    >>> ml = MemoryLayer(max_entries=50)
    >>> ml.add("user", "What is CLA?")
    >>> ml.add("assistant", "CLA stands for Clean Layer Architecture...")
    >>> ctx = ml.get_context(max_tokens=500)
    """

    def __init__(self, max_entries: int = 100, expiry_seconds: float = 86_400.0, session_id: str = ""):
        self.max_entries = max_entries
        self.expiry_seconds = expiry_seconds
        self.session_id = session_id
        self._episodic: List[MemoryEntry] = []
        self._semantic: Dict[str, Any] = {}
        self._preferences: Dict[str, Any] = {}

    def add(self, role: str, content: str, importance: float = 0.5):
        self._episodic.append(MemoryEntry(role=role, content=content,
                                          session_id=self.session_id, importance=importance))
        self._expire()
        if len(self._episodic) > self.max_entries:
            self._episodic.sort(key=lambda e: (e.importance, e.timestamp))
            self._episodic = self._episodic[-self.max_entries:]

    def set_fact(self, key: str, value: Any):
        self._semantic[key] = value

    def set_preference(self, key: str, value: Any):
        self._preferences[key] = value

    def get_context(self, max_tokens: int = 2000) -> List[Dict[str, str]]:
        self._expire()
        turns = sorted(self._episodic, key=lambda e: e.timestamp)
        result, total = [], 0
        char_limit = max_tokens * 4
        for entry in reversed(turns):
            if total + len(entry.content) > char_limit:
                break
            result.insert(0, {"role": entry.role, "content": entry.content})
            total += len(entry.content)
        return result

    def clear(self, preserve_semantic: bool = True):
        self._episodic.clear()
        if not preserve_semantic:
            self._semantic.clear()
            self._preferences.clear()

    def _expire(self):
        cutoff = time.time() - self.expiry_seconds
        self._episodic = [e for e in self._episodic if e.timestamp > cutoff]

    def summary(self) -> Dict[str, Any]:
        return {
            "episodic_turns": len(self._episodic),
            "semantic_facts": len(self._semantic),
            "preferences": len(self._preferences),
        }
