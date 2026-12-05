"""Unified one-click launcher for HaloOverlay (Python analyzer + C++ overlay) with clean shutdown.

Usage:
    python HaloOverlay/tools/launcher.py [--direction-first] [--hop 0.05] [--device auto|cuda|cpu] [--record out.jsonl]
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "analyzer"
OVERLAY_EXE = ROOT / "overlay" / "build" / "Release" / "HaloOverlay.exe"
RECORD_SCRIPT = ROOT / "tools" / "record.py"


def find_python() -> Path:
    for candidate in (
        ANALYZER_DIR / ".venv" / "Scripts" / "python.exe",
        ANALYZER_DIR / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return Path(sys.executable)


def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str], Path]]:
    py = str(find_python())
    ports = [str(args.port)]
    cmds: list[tuple[str, list[str], Path]] = []

    if args.record:
        rec_port = args.record_port
        ports.append(str(rec_port))
        cmds.append(("recorder", [py, str(RECORD_SCRIPT), "--port", str(rec_port), str(args.record)], ROOT))

    analyzer_cmd = [
        py, "-m", "halo_analyzer",
        "--input", args.input,
        "--device", args.device,
        "--ports", ",".join(ports),
    ]
    if args.hop is not None:
        analyzer_cmd += ["--hop", str(args.hop)]
    if args.direction_first:
        analyzer_cmd += ["--direction-first"]
    if args.no_warmup:
        analyzer_cmd += ["--no-warmup"]
    if args.config:
        analyzer_cmd += ["--config", str(args.config)]
    cmds.append(("analyzer", analyzer_cmd, ANALYZER_DIR))

    if not args.analyzer_only:
        overlay_path = Path(args.overlay_exe) if args.overlay_exe else OVERLAY_EXE
        if overlay_path.is_file():
            overlay_cmd = [str(overlay_path)]
            if args.stats:
                overlay_cmd.append("--stats")
            cmds.append(("overlay", overlay_cmd, overlay_path.parent))
        else:
            print(f"[launcher] overlay binary not found at {overlay_path}; running analyzer only", file=sys.stderr)
    return cmds


def _terminate_all(procs: list[tuple[str, subprocess.Popen]]) -> None:
    for name, proc in procs:
        if proc.poll() is None:
            print(f"[launcher] stopping {name} (pid={proc.pid})")
            proc.terminate()
    deadline = time.monotonic() + 3.0
    for _, proc in procs:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            proc.kill()


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="loopback", help="loopback or path to WAV file")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--port", type=int, default=47800)
    ap.add_argument("--hop", type=float, default=None, help="analysis hop in seconds (e.g. 0.05)")
    ap.add_argument("--direction-first", action="store_true", help="enable 2-stage direction-first marker mode")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--overlay-exe", type=Path, default=None)
    ap.add_argument("--analyzer-only", action="store_true")
    ap.add_argument("--stats", action="store_true", help="pass --stats to HaloOverlay.exe")
    ap.add_argument("--record", type=Path, default=None, help="also record UDP stream to JSONL file")
    ap.add_argument("--record-port", type=int, default=47801)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    commands = build_commands(args)
    procs: list[tuple[str, subprocess.Popen]] = []
    try:
        for name, cmd, cwd in commands:
            print(f"[launcher] starting {name}: {' '.join(cmd)}")
            procs.append((name, subprocess.Popen(cmd, cwd=cwd)))
        while procs:
            for name, proc in procs:
                code = proc.poll()
                if code is not None:
                    print(f"[launcher] {name} exited with code {code}")
                    _terminate_all(procs)
                    return code
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[launcher] interrupted; shutting down...")
        _terminate_all(procs)
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
