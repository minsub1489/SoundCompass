"""Message format v1 to the overlay (design doc section 6)."""
import json
import socket
from dataclasses import asdict, dataclass

CLASSES = ("Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot", "Impact", "Item",
           "Reload", "Throwable", "Vehicle", "Voice", "Unknown")

STAGES = ("direction", "classified")


@dataclass
class Event:
    id: int
    cls: str
    conf: float
    az: float
    fb: float
    level: float
    dist_m: float | None = None
    dist_bin: str | None = None
    dist_src: str | None = None
    elev_m: float | None = None
    pending: bool = False
    stage: str | None = None
    muffled: float | None = None


def encode(events: list[Event], mode: str, t: float) -> bytes:
    out = []
    for event in events:
        if event.pending:
            if event.cls not in CLASSES and event.cls != "Other":
                raise ValueError(f"unknown class {event.cls!r}")
        elif event.cls not in CLASSES:
            raise ValueError(f"unknown class {event.cls!r}")
        if event.stage is not None and event.stage not in STAGES:
            raise ValueError(f"unknown stage {event.stage!r}")
        row = asdict(event)
        item = {k: row[k] for k in ("id", "cls", "conf", "az", "fb", "dist_m", "dist_bin", "dist_src", "elev_m", "level")}
        if event.pending:
            item["pending"] = True
        if event.stage is not None:
            item["stage"] = event.stage
        if event.muffled is not None:
            item["muffled"] = float(event.muffled)
        out.append(item)
    return json.dumps({"v": 1, "src": "model", "mode": mode, "t": t, "events": out}).encode("utf-8")


class Sender:
    def __init__(self, ports: list[int]):
        self.ports = list(ports)
        self.socket: socket.socket | None = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, payload: bytes) -> None:
        if self.socket is None:
            return
        for port in self.ports:
            try:
                self.socket.sendto(payload, ("127.0.0.1", port))
            except OSError:
                pass  # nobody listening is fine; the overlay may start later

    def close(self) -> None:
        if self.socket is not None:
            try:
                self.socket.close()
            finally:
                self.socket = None

    def __enter__(self) -> "Sender":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
