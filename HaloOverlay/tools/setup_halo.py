"""One-time setup for HaloOverlay: venv, Python dependencies, overlay build, model prefetch.

Usage:
    python HaloOverlay/tools/setup_halo.py [--cuda|--cpu] [--skip-pip] [--skip-build] [--skip-model]

An NVIDIA GPU is detected automatically and the CUDA 12.6 PyTorch build is preferred; a missing GPU
or a failed CUDA download falls back to the CPU build. Run HaloOverlay/setup_halo.bat instead of
calling this directly; it finds Python 3.12 for you. Safe to run again: finished steps are skipped.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYZER_DIR = ROOT / "analyzer"
REQUIREMENTS = ANALYZER_DIR / "requirements.txt"
BUILD_DIR = ROOT / "overlay" / "build"
OVERLAY_EXE = BUILD_DIR / "Release" / "HaloOverlay.exe"
PREFETCH_SCRIPT = ROOT / "tools" / "prefetch_model.py"
PYTORCH_CUDA_INDEX = "https://download.pytorch.org/whl/cu126"


class SetupError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[setup] {message}", flush=True)


def run(cmd: list, cwd: Path | None = None) -> subprocess.CompletedProcess:
    printable = " ".join(str(part) for part in cmd)
    log(printable)
    result = subprocess.run([str(part) for part in cmd], cwd=cwd)
    if result.returncode != 0:
        raise SetupError(f"command failed with exit code {result.returncode}: {printable}")
    return result


def venv_python() -> Path | None:
    for candidate in (
        ANALYZER_DIR / ".venv" / "Scripts" / "python.exe",
        ANALYZER_DIR / ".venv" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return None


def ensure_venv() -> Path:
    python = venv_python()
    if python is not None:
        log(f"analyzer venv found: {python}")
        return python
    log("creating analyzer virtual environment")
    run([sys.executable, "-m", "venv", ANALYZER_DIR / ".venv"])
    python = venv_python()
    if python is None:
        raise SetupError("venv creation finished but no interpreter was found")
    return python


def torch_state(python: Path) -> str | None:
    """'cuda', 'cpu', or None when torch is missing or broken in the venv."""
    probe = [python, "-c", "import torch; print('cuda' if torch.version.cuda else 'cpu')"]
    result = subprocess.run([str(part) for part in probe], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def nvidia_gpu_name() -> str | None:
    """First NVIDIA GPU name reported by the driver, or None when there is no usable driver."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    result = subprocess.run(
        [exe, "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return None
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return names[0] if names else None


def use_cuda(args: argparse.Namespace, python: Path) -> bool:
    if args.cuda:
        return True
    if args.cpu:
        return False
    if torch_state(python) == "cuda":
        log("the venv already has a CUDA PyTorch build")
        return True
    gpu = nvidia_gpu_name()
    if gpu is not None:
        log(f"NVIDIA GPU detected ({gpu}); preferring the CUDA 12.6 PyTorch build")
        return True
    log("no NVIDIA GPU detected; using the CPU PyTorch build")
    return False


def torch_pins() -> list[str]:
    pins = []
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        name = line.split("==", 1)[0].strip()
        if name in {"torch", "torchaudio", "torchvision"}:
            pins.append(line.strip())
    return pins


def install_dependencies(python: Path, cuda: bool, allow_fallback: bool) -> None:
    run([python, "-m", "pip", "install", "-U", "pip"])
    plain = [python, "-m", "pip", "install", "-r", REQUIREMENTS]
    if not cuda:
        run(plain)
        return
    log(f"using the CUDA 12.6 PyTorch index: {PYTORCH_CUDA_INDEX}")
    try:
        if torch_state(python) == "cpu":
            log("replacing the CPU PyTorch build with the CUDA 12.6 build")
            run([python, "-m", "pip", "install", "--force-reinstall", "--no-deps",
                 *torch_pins(), "--index-url", PYTORCH_CUDA_INDEX])
        run([*plain, "--extra-index-url", PYTORCH_CUDA_INDEX])
    except SetupError:
        if not allow_fallback:
            raise
        log("CUDA PyTorch install failed; falling back to the CPU build")
        run(plain)


def find_cmake() -> Path | None:
    found = shutil.which("cmake")
    if found:
        return Path(found)
    for env_name in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(env_name)
        if not base:
            continue
        vswhere = Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if not vswhere.is_file():
            continue
        result = subprocess.run(
            [vswhere, "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True, text=True, check=False,
        )
        installations = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if not installations:
            continue
        candidate = (
            Path(installations[-1]) / "Common7" / "IDE" / "CommonExtensions"
            / "Microsoft" / "CMake" / "CMake" / "bin" / "cmake.exe"
        )
        if candidate.is_file():
            return candidate
    return None


def build_overlay() -> None:
    if OVERLAY_EXE.is_file():
        log(f"overlay already built: {OVERLAY_EXE}")
        return
    cmake = find_cmake()
    if cmake is None:
        raise SetupError(
            "cmake not found. Install CMake 3.20+ or Visual Studio 2022 with the "
            "'Desktop development with C++' workload, then run setup again."
        )
    if not (BUILD_DIR / "CMakeCache.txt").is_file():
        configure = [cmake, "-S", ROOT / "overlay", "-B", BUILD_DIR]
        if sys.platform == "win32":
            configure += ["-G", "Visual Studio 17 2022", "-A", "x64"]
        run(configure)
    else:
        log("reusing the existing cmake cache")
    run([cmake, "--build", BUILD_DIR, "--config", "Release"])
    if not OVERLAY_EXE.is_file():
        raise SetupError(f"build finished but {OVERLAY_EXE} is missing")


def prefetch_model(python: Path) -> None:
    run([python, PREFETCH_SCRIPT], cwd=ANALYZER_DIR)


def verify(python: Path) -> None:
    check = (
        "import numpy, scipy, soundfile, pyaudiowpatch, torch, torchaudio, torchvision;"
        "print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
    )
    run([python, "-c", check])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--cuda", action="store_true",
                        help="force the CUDA 12.6 PyTorch build")
    device.add_argument("--cpu", action="store_true",
                        help="force the CPU PyTorch build even when an NVIDIA GPU is present")
    parser.add_argument("--skip-pip", action="store_true", help="do not touch the venv dependencies")
    parser.add_argument("--skip-build", action="store_true", help="do not build the C++ overlay")
    parser.add_argument("--skip-model", action="store_true", help="do not prefetch the mn10 backbone")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    if sys.version_info[:2] != (3, 12):
        print(f"[setup] error: Python 3.12 is required, this is {sys.version.split()[0]}", file=sys.stderr)
        return 1
    args = parse_args(argv)
    try:
        python = ensure_venv()
        cuda = use_cuda(args, python)
        if not args.skip_pip:
            install_dependencies(python, cuda, allow_fallback=not args.cuda)
        if not args.skip_build:
            build_overlay()
        if not args.skip_model:
            prefetch_model(python)
        if not args.skip_pip:
            verify(python)
    except SetupError as error:
        print(f"[setup] error: {error}", file=sys.stderr)
        return 1
    log("setup complete; run launch_halo.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
