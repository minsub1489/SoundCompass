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

    def __init__(self, max_gap_deg: float = 20.0, ttl_hops: int = 0):
        self.max_gap_deg = max_gap_deg
        self.ttl_hops = max(0, int(ttl_hops))
        self.previous: list[tuple[int, Detection]] = []
        self._coasting: list[tuple[int, Detection, int]] = []  # (id, last detection, missed hops)
        self.next_id = 1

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
        pool = [(tid, det, 0) for tid, det in self.previous] + list(self._coasting)
        candidates = []
        for i, d in enumerate(detections):
            for j, (tid, p, age) in enumerate(pool):
                ok, prio = self._compatible(p.cls, d.cls)
                gap = _gap(d.az, p.az)
                if ok and gap <= self.max_gap_deg:
                    candidates.append((prio, age, gap, i, j))
        candidates.sort()

        result: list[tuple[int, bool] | None] = [None] * len(detections)
        taken = set()
        for _, _, _, i, j in candidates:
            if result[i] is None and j not in taken:
                result[i] = (pool[j][0], False)
                taken.add(j)
        for i, r in enumerate(result):
            if r is None:
                result[i] = (self.next_id, True)
                self.next_id += 1

        self.previous = [(r[0], d) for r, d in zip(result, detections)]
        if self.ttl_hops > 0:
            self._coasting = [(tid, det, age + 1) for j, (tid, det, age) in enumerate(pool)
                              if j not in taken and age + 1 <= self.ttl_hops]
        else:
            self._coasting = []
        return result

    def clear(self) -> None:
        self.previous = []
        self._coasting = []
