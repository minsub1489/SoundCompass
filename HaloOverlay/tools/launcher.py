"""Unified one-click launcher for HaloOverlay (Python analyzer + C++ overlay) with clean shutdown.

Usage:
    python HaloOverlay/tools/launcher.py [--direction-first] [--hop 0.05] [--device auto|cuda|cpu] [--record out.jsonl]
"""
from __future__ import annotations

import argparse
import ctypes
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

# A GUI child such as HaloOverlay.exe survives its console window closing. Holding the children in a
# job object with KILL_ON_JOB_CLOSE ties them to this launcher instead: when the launcher exits for any
# reason (console closed, Task Manager, crash), Windows closes the job handle and terminates them too.
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


if sys.platform == "win32":
    from ctypes import wintypes

    class _JobBasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JobIoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobBasicLimits),
            ("IoInfo", _JobIoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    _kernel32.CloseHandle.restype = wintypes.BOOL


def create_job():
    """Creates the kill-on-close job, or returns None where job objects are unavailable."""
    if sys.platform != "win32":
        return None
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = _JobExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not _kernel32.SetInformationJobObject(job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits), ctypes.sizeof(limits)):
        _kernel32.CloseHandle(job)
        return None
    return job


def assign_to_job(job, proc) -> bool:
    """Puts a Popen child into the job. Children of that child inherit it too."""
    if job is None or proc is None:
        return False
    if not _kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(proc._handle)):
        print(f"[launcher] warning: cannot put {proc.pid} in the auto-close job; "
              f"closing the console may leave it running", file=sys.stderr)
        return False
    return True


def close_job(job) -> None:
    """Closing the last handle to the job terminates every process still in it."""
    if job is not None:
        _kernel32.CloseHandle(job)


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
            if args.mouse_pitch == "desktop":
                overlay_cmd.append("--mouse-pitch-any-cursor")
            elif args.mouse_pitch == "game":
                overlay_cmd.append("--mouse-pitch-hidden-cursor")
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
    ap.add_argument("--mouse-pitch", choices=("game", "desktop"), default=None,
                    help="game: tilt only while the game hides the cursor; desktop: any mouse move tilts the ring. "
                         "Asked at start when omitted and run from a console.")
    ap.add_argument("--record", type=Path, default=None, help="also record UDP stream to JSONL file")
    ap.add_argument("--record-port", type=int, default=47801)
    return ap.parse_args(argv)


def ask_mouse_pitch() -> str:
    print("마우스 피치 연동 방식을 고르세요.")
    print("  1) 게임 모드: 게임이 커서를 숨겼을 때만 링이 기웁니다 (기본)")
    print("  2) 바탕화면 모드: 게임 없이도 마우스를 움직이면 링이 기웁니다")
    try:
        answer = input("번호 [1]: ").strip()
    except EOFError:
        answer = ""
    return "desktop" if answer == "2" else "game"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mouse_pitch is None and not args.analyzer_only and sys.stdin.isatty():
        args.mouse_pitch = ask_mouse_pitch()
    commands = build_commands(args)
    procs: list[tuple[str, subprocess.Popen]] = []
    job = create_job()
    if sys.platform == "win32" and job is None:
        print("[launcher] warning: could not create the auto-close job; "
              "closing the console may leave the overlay running", file=sys.stderr)
    try:
        for name, cmd, cwd in commands:
            print(f"[launcher] starting {name}: {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, cwd=cwd)
            assign_to_job(job, proc)
            procs.append((name, proc))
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
    finally:
        close_job(job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
