"""Offline deterministic A/B comparison on real recorded UE session (collect_map/loopback.wav + session.jsonl).

Streams collect_map/loopback.wav through HaloOverlay's Windower + Analyzer (with gcc_phat spatial)
and scores emitted events against UE ground-truth events in collect_map/session.jsonl using compare_streams.py.
"""
import gc
import json
import sys
from pathlib import Path

import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT / "HaloOverlay" / "analyzer"
TOOLS = ROOT / "HaloOverlay" / "tools"
MAP_DIR = ROOT / "HaloOverlay" / "training" / "diagnosis" / "surround71" / "collect_map"

sys.path.insert(0, str(AN))
sys.path.insert(0, str(TOOLS))

from compare_streams import compare  # noqa: E402
from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.pipeline import Analyzer  # noqa: E402
from halo_analyzer.protocol import encode  # noqa: E402


def run_classifier_on_session(clf_name: str, wav_audio, sr: int, t0: float, ue_records: list[dict]) -> dict:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config(None)
    clf = load_adapter(clf_name, ROOT / "HaloOverlay" / "training", dev)
    spa = load_adapter("gcc_phat", ROOT / "HaloOverlay" / "training", dev)
    analyzer = Analyzer(clf, spa, "gcc_phat", cfg)
    windower = Windower(hop_s=cfg.hop_s)

    block_n = int(round(0.1 * sr))
    model_records = []
    win_idx = 0
    for off in range(0, len(wav_audio), block_n):
        blk = wav_audio[off:off + block_n]
        if len(blk) == 0:
            break
        for win in windower.push(blk, sr):
            t = win_idx * windower.hop_s
            win_idx += 1
            mode, events = analyzer.process(win, sr, t)
            msg = json.loads(encode(events, mode, t).decode("utf-8"))
            model_records.append({"recv": t0 + t + 1.0, "msg": msg})

    combined = sorted(ue_records + model_records, key=lambda r: r["recv"])
    metrics = compare(combined, window_s=1.0, max_az_err=30.0)
    del clf, spa, analyzer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def main():
    meta = json.loads((MAP_DIR / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    wav, sr = sf.read(str(MAP_DIR / "loopback.wav"), dtype="float32", always_2d=True)
    ue_records = [
        json.loads(line)
        for line in (MAP_DIR / "session.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("msg", {}).get("src") == "ue"
    ]
    results = {}
    for clf_name in ("head_efficientat_mn10_game", "head_gpu_ensemble"):
        res = run_classifier_on_session(clf_name, wav, sr, t0, ue_records)
        results[clf_name] = res
        scalars = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "per_class"}
        print(f"{clf_name:28s} -> {scalars}", flush=True)
        print(f"  per_class: {res['per_class']}", flush=True)
    (ROOT / "HaloOverlay" / "training" / "diagnosis" / "gpu_real_session_ab.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
