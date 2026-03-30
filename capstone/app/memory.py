"""
Minimal memory store with simple fact extraction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import re


@dataclass
class Fact:
    text: str
    confidence: float = 0.6


@dataclass
class MemoryStore:
    recent_messages: List[str] = field(default_factory=list)
    facts: List[Fact] = field(default_factory=list)
    max_messages: int = 6
    max_facts: int = 20

    def add_message(self, message: str) -> None:
        self.recent_messages.append(message)
        if len(self.recent_messages) > self.max_messages:
            self.recent_messages.pop(0)

    def add_facts_from_user(self, text: str) -> None:
        facts = extract_facts(text)
        for f in facts:
            self.facts.append(Fact(text=f))
        self.facts = self.facts[-self.max_facts :]

    def format_memory(self) -> str:
        if not self.facts:
            return "(none)"
        return "\n".join([f"- {f.text}" for f in self.facts])

    def format_recent(self) -> str:
        if not self.recent_messages:
            return "(none)"
        return "\n".join(self.recent_messages)


def extract_facts(text: str) -> List[str]:
    # Simple pattern-based extraction for demo purposes
    patterns = [
        r"my name is ([A-Za-z]+)",
        r"i work as a ([A-Za-z ]+)",
        r"i prefer ([A-Za-z ]+)",
        r"my goal is ([A-Za-z ]+)",
    ]
    facts = []
    lower = text.lower()
    for p in patterns:
        m = re.search(p, lower)
        if m:
            facts.append(m.group(0))
    return facts
