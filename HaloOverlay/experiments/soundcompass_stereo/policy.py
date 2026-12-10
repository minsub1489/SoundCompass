"""Display-policy primitives extracted from the 2026-12-01 stereo replay.

The replay compared two policies:

    direct          first top-1 label, no confidence gate
    direction_first neutral direction marker at detection, then the type icon
                    after two consecutive ticks at confidence >= 0.65

The important detail is that both policies share one classifier trace. The type
icon statistics therefore come from the confidence gate alone; the neutral
marker is a separate UI state. Keep the two decisions separate when porting this
to the live analyzer.

`first_type` is the offline helper used by experiment.py. `ConfirmationGate` is
the same rule with state, for a pipeline that receives one score vector per
window instead of a complete trace.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, NamedTuple


class Tick(NamedTuple):
    tick: int
    label: str
    confidence: float


@dataclass(frozen=True)
class Policy:
    floor: float
    streak: int
    neutral_marker: bool = False


DIRECT = Policy(floor=0.0, streak=1)
DIRECTION_FIRST = Policy(floor=0.65, streak=2, neutral_marker=True)


def first_type(trace: Iterable[Tick], policy: Policy) -> tuple[int | None, str, float | None]:
    """First tick that confirms a label under the policy, or (None, "", None)."""
    prev: str | None = None
    run = 0
    for tick, label, confidence in trace:
        if confidence < policy.floor:
            prev, run = None, 0
            continue
        run = run + 1 if prev == label else 1
        prev = label
        if run >= policy.streak:
            return tick, label, confidence
    return None, "", None


class ConfirmationGate:
    """Stateful version of first_type for one score vector per analysis window."""

    def __init__(self, policy: Policy = DIRECTION_FIRST):
        self.policy = policy
        self.prev: str | None = None
        self.run = 0

    def update(self, label: str, confidence: float) -> tuple[str, float] | None:
        """Return (label, confidence) on the confirming window, else None."""
        if confidence < self.policy.floor:
            self.prev, self.run = None, 0
            return None
        self.run = self.run + 1 if self.prev == label else 1
        self.prev = label
        if self.run >= self.policy.streak:
            return label, confidence
        return None

    def reset(self) -> None:
        self.prev, self.run = None, 0
