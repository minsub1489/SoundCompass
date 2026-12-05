"""python -m halo_analyzer --input loopback|<wav> --classifier head_efficientat_mn10_game --spatial gcc_phat|none --ports 47800[,47801]

The default classifier is EfficientAT mn10 with a head trained on the public scenes plus sounds rendered by UE
(Saved/ModelEval/diagnosis/train_game_head.py); about 17 ms a window on CUDA, 40 ms on CPU.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .adapters import load_adapter
from .audio import FileSource, LoopbackSource, RealtimeWindows, Windower
from .pipeline import Analyzer, AnalyzerConfig
from .protocol import Sender, encode

HERE = Path(__file__).resolve().parent


def warmup_models(classifier, spatial=None, sr: int = 48000, runs: int = 2) -> None:
    """Pay CUDA/torch/resampler cold-start cost before audio streaming starts so the first sound does not stall."""
    if hasattr(classifier, "warmup"):
        classifier.warmup(sr=sr, runs=runs)
    else:
        dummy_mono = np.zeros((sr, 1), dtype=np.float32)
        for _ in range(max(1, runs)):
            classifier.predict(dummy_mono, sr)
    if spatial is not None and spatial is not classifier:
        if hasattr(spatial, "warmup"):
            spatial.warmup(sr=sr, runs=runs)
        else:
            dummy_stereo = np.zeros((sr, 2), dtype=np.float32)
            spatial.predict(dummy_stereo, sr)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def load_config(path: Path) -> AnalyzerConfig:
    if not path.exists():
        print(f"halo_analyzer: config {path} not found, using defaults", file=sys.stderr)
        return AnalyzerConfig()
    return AnalyzerConfig(**json.loads(path.read_text(encoding="utf-8")))


def input_error(path: Path) -> str | None:
    """A clear reason the WAV cannot be used, or None."""
    if not path.is_file():
        return f"input WAV not found: {path}"
    import soundfile as sf
    try:
        sf.info(str(path))
    except (OSError, RuntimeError) as exc:
        return f"cannot read input WAV {path}: {exc}"
    return None


def process_stream(source, windower, analyzer, sender, policy=None, clock=time.perf_counter, rewind_s=None):
    """Analyse the newest window and skip stale buffered audio when the analyzer falls behind real time.

    The source is read without analysis until the audio clock reaches wall time (minus one hop), so a slow hop
    drops stale windows instead of queueing them. RealtimeWindows still guards a push that returns several.
    """
    policy = policy if policy is not None else RealtimeWindows()
    if rewind_s is None:
        rewind_s = getattr(windower, "hop_s", 0.1)
    start = clock()
    blocks, audio_t, finished = iter(source), 0.0, False
    while not finished:
        pending, sr = [], None
        while True:
            try:
                block, sr = next(blocks)
            except StopIteration:
                finished = True
                break
            audio_t += len(block) / sr
            pending += windower.push(block, sr)
            if audio_t >= clock() - start - rewind_s:
                break
        if sr is not None:
            for window in policy.latest(pending):
                t = clock() - start
                mode, events = analyzer.process(window, sr, t)
                sender.send(encode(events, mode, t))
    return policy


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="loopback", help="loopback or a WAV file played in real time")
    ap.add_argument("--classifier", default="head_efficientat_mn10_game")
    ap.add_argument("--spatial", default="gcc_phat", help="spatial adapter name, or none")
    ap.add_argument("--modeleval", type=Path, default=HERE.parents[2] / "Saved" / "ModelEval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ports", default="47800")
    ap.add_argument("--config", type=Path, default=HERE.parent / "analyzer.json")
    ap.add_argument("--hop", type=float, default=None, help="override analysis hop in seconds (e.g. 0.05)")
    ap.add_argument("--direction-first", action="store_true", help="emit neutral direction marker before class confirmation")
    ap.add_argument("--no-warmup", action="store_true", help="skip dummy startup inference warmup")
    args = ap.parse_args(argv)

    if args.input != "loopback":
        problem = input_error(Path(args.input))
        if problem is not None:
            print(f"halo_analyzer: {problem}", file=sys.stderr)
            return 2
    config = load_config(args.config)
    if args.hop is not None:
        config.hop_s = max(0.02, float(args.hop))
    if args.direction_first:
        config.direction_first = True
    device = resolve_device(args.device)
    classifier = load_adapter(args.classifier, args.modeleval, device)
    if args.spatial == "none":
        spatial = None
    elif args.spatial == args.classifier:
        spatial = classifier  # one model for class and direction, loaded once
    else:
        spatial = load_adapter(args.spatial, args.modeleval, device)
    if not args.no_warmup:
        warmup_models(classifier, spatial)
    analyzer = Analyzer(classifier, spatial, None if spatial is None else args.spatial, config)
    source = LoopbackSource() if args.input == "loopback" else FileSource(Path(args.input))
    sender = Sender([int(p) for p in args.ports.split(",")])
    try:
        process_stream(source, Windower(hop_s=config.hop_s), analyzer, sender)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
