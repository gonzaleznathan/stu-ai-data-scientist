"""The step-by-step record of what was done, by whom, and why."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime


@dataclass(frozen=True)
class Step:
    who: str  # "Python", "You" or the model's name
    title: str
    detail: str
    at: str


@dataclass
class Record:
    steps: list[Step] = field(default_factory=list)

    def add(self, who: str, title: str, detail: str) -> None:
        self.steps.append(Step(who, title, detail, datetime.now(UTC).strftime("%H:%M:%S UTC")))

    def as_dicts(self) -> list[dict[str, str]]:
        return [asdict(s) for s in self.steps]
