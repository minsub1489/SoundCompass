"""Download the EfficientAT mn10 backbone into the torch hub cache before the first analyzer run.

The head weights ship with the repository; the 20 MB backbone is fetched once from the EfficientAT
GitHub release. Running this from setup_halo.py turns an offline first run into a clear setup error.
"""
from __future__ import annotations

import sys
from pathlib import Path

ANALYZER_DIR = Path(__file__).resolve().parents[1] / "analyzer"
sys.path.insert(0, str(ANALYZER_DIR))

from halo_analyzer.models.efficientat.model import get_model  # noqa: E402


def main() -> int:
    print("[setup] fetching the EfficientAT mn10 backbone", flush=True)
    get_model(width_mult=1.0, pretrained_name="mn10_as")
    print("[setup] mn10 backbone is in the torch hub cache", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
