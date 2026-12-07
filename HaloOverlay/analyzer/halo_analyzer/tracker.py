"""Stable ids: a detection continues the previous hop's track of the same class within max_gap_deg."""
from dataclasses import dataclass


@dataclass
class Detection:
    cls: str
    az: float


def _gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class Tracker:
    """Stable ids with optional coasting across brief dropout hops and Unknown -> class promotion."""

    def __init__(self, max_gap_deg: float = 20.0, grace_hops: int | None = None, ttl_hops: int = 0):
        self.max_gap_deg = max_gap_deg
        resolved = grace_hops if grace_hops is not None else ttl_hops
        self.grace_hops = max(0, int(resolved))
        self.ttl_hops = self.grace_hops
        self._tracks: list[tuple[int, Detection, int]] = []  # (id, last detection, missed hops)
        self.next_id = 1

    @property
    def previous(self) -> list[tuple[int, Detection]]:
        return [(tid, det) for tid, det, missed in self._tracks if missed == 0]

    @staticmethod
    def _compatible(prev_cls: str, new_cls: str) -> tuple[bool, int]:
        """(can match, priority: 0 exact class match, 1 Unknown -> classified promotion)."""
        if prev_cls == new_cls:
            return True, 0
        if prev_cls == "Unknown" and new_cls != "Unknown":
            return True, 1
        return False, 2

    def assign(self, detections: list[Detection]) -> list[tuple[int, bool]]:
        """(id, is new track) per detection, in input order. Exact-class closest pairs match before promotion."""
        candidates = []
        for i, d in enumerate(detections):
            for j, (_, p, age) in enumerate(self._tracks):
                ok, prio = self._compatible(p.cls, d.cls)
                gap = _gap(d.az, p.az)
                if ok and gap <= self.max_gap_deg:
                    candidates.append((prio, age, gap, i, j))
        candidates.sort()
        result: list[tuple[int, bool] | None] = [None] * len(detections)
        taken = set()
        for _, _, _, i, j in candidates:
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

    def clear(self) -> None:
        self._tracks = []
