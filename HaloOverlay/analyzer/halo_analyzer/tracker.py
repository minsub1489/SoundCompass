"""Stable ids: a detection continues the previous hop's track of the same class within max_gap_deg."""
from dataclasses import dataclass


@dataclass
class Detection:
    cls: str
    az: float


def _gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class Tracker:
    def __init__(self, max_gap_deg: float = 20.0, grace_hops: int = 0):
        self.max_gap_deg = max_gap_deg
        self.grace_hops = max(0, int(grace_hops))
        self._tracks: list[tuple[int, Detection, int]] = []
        self.next_id = 1

    @property
    def previous(self) -> list[tuple[int, Detection]]:
        return [(tid, det) for tid, det, _ in self._tracks]

    def assign(self, detections: list[Detection]) -> list[tuple[int, bool]]:
        """(id, is new track) per detection, in input order. Closest pairs are matched first."""
        pairs = sorted((_gap(d.az, p.az), i, j) for i, d in enumerate(detections)
                       for j, (_, p, _) in enumerate(self._tracks) if d.cls == p.cls and _gap(d.az, p.az) <= self.max_gap_deg)
        result: list[tuple[int, bool] | None] = [None] * len(detections)
        taken = set()
        for _, i, j in pairs:
            if result[i] is None and j not in taken:
                result[i] = (self._tracks[j][0], False)
                taken.add(j)
        for i, r in enumerate(result):
            if r is None:
                result[i] = (self.next_id, True)
                self.next_id += 1
        updated = [(r[0], d, 0) for r, d in zip(result, detections)]
        for j, (tid, det, missed) in enumerate(self._tracks):
            if j not in taken and missed + 1 <= self.grace_hops:
                updated.append((tid, det, missed + 1))
        self._tracks = updated
        return result
