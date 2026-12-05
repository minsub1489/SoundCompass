"""python -m halo_analyzer --input loopback|<wav> --classifier auto --spatial gcc_phat|none --ports 47800[,47801]

The default classifier is EfficientAT mn10 with a head trained on the public scenes plus sounds rendered by UE
(Saved/ModelEval/diagnosis/train_game_head.py); about 11 ms a window on CUDA, 36 ms on CPU. CLAP larger_general with the
same kind of head is available with --classifier head_clap_general_game (42 ms on CUDA, 344 ms on CPU); it scored higher
on the synthetic scenes but tracked the Lvl_HaloTest map worse, so it is not the default.
"""
import argparse
import json
import time
from pathlib import Path

from .adapters import load_adapter
from .audio import FileSource, LoopbackSource, Windower
from .pipeline import Analyzer, AnalyzerConfig
from .protocol import Sender, encode

HERE = Path(__file__).resolve().parent


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def resolve_classifier(requested: str, device: str) -> str:
    """Explicit names pass through. 'auto' keeps EfficientAT: it matched the game's sound classes better than CLAP on
    Lvl_HaloTest; pass head_clap_general_game to try CLAP where a GPU makes its 42 ms affordable."""
    if requested != "auto":
        return requested
    return "head_efficientat_mn10_game"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="loopback", help="loopback or a WAV file played in real time")
    ap.add_argument("--classifier", default="auto")
    ap.add_argument("--spatial", default="gcc_phat", help="spatial adapter name, or none")
    ap.add_argument("--modeleval", type=Path, default=HERE.parents[2] / "Saved" / "ModelEval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ports", default="47800")
    ap.add_argument("--config", type=Path, default=HERE.parent / "analyzer.json")
    args = ap.parse_args(argv)

    config = AnalyzerConfig(**json.loads(args.config.read_text(encoding="utf-8"))) if args.config.exists() else AnalyzerConfig()
    device = resolve_device(args.device)
    classifier_name = resolve_classifier(args.classifier, device)
    classifier = load_adapter(classifier_name, args.modeleval, device)
    if args.spatial == "none":
        spatial = None
    elif args.spatial == classifier_name:
        spatial = classifier  # one model for class and direction, loaded once
    else:
        spatial = load_adapter(args.spatial, args.modeleval, device)
    analyzer = Analyzer(classifier, spatial, None if spatial is None else args.spatial, config)
    source = LoopbackSource() if args.input == "loopback" else FileSource(Path(args.input))
    sender = Sender([int(p) for p in args.ports.split(",")])
    windower = Windower()
    start = time.perf_counter()
    try:
        for block, sr in source:
            for window in windower.push(block, sr):
                t = time.perf_counter() - start
                mode, events = analyzer.process(window, sr, t)
                sender.send(encode(events, mode, t))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
