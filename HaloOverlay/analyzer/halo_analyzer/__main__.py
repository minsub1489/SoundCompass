"""python -m halo_analyzer --input loopback|<wav> --classifier auto --spatial gcc_phat|none --ports 47800[,47801]

The default classifier is EfficientAT mn10 with a head trained on the public scenes plus sounds rendered by UE
(HaloOverlay/training/diagnosis/train_game_head.py); about 11 ms a window on CUDA, 36 ms on CPU. CLAP larger_general with the
same kind of head is available with --classifier head_clap_general_game (42 ms on CUDA, 344 ms on CPU); it scored higher
on the synthetic scenes but tracked the Lvl_HaloTest map worse, so it is not the default.
"""
import argparse
from dataclasses import fields
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .adapters import load_adapter
from .audio import FileSource, LoopbackSource, RealtimeWindows, Windower
from .pipeline import Analyzer, AnalyzerConfig
from .protocol import Sender, encode

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE.parent / "analyzer.json"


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


def resolve_classifier(requested: str, device: str) -> str:
    """Explicit names pass through. 'auto' keeps EfficientAT: it matched the game's sound classes better than CLAP on
    Lvl_HaloTest; pass head_clap_general_game to try CLAP where a GPU makes its 42 ms affordable."""
    if requested != "auto":
        return requested
    return "head_efficientat_mn10_game"


def load_config(config_path: Path | None) -> AnalyzerConfig:
    if config_path is None:
        if not DEFAULT_CONFIG.exists():
            print(f"halo_analyzer: config {DEFAULT_CONFIG} not found, using defaults", file=sys.stderr)
            return AnalyzerConfig()
        path = DEFAULT_CONFIG
    else:
        if not config_path.exists():
            raise SystemExit(f"config file not found: {config_path}")
        path = config_path

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"config must be a JSON object: {path}")
    valid_keys = {f.name for f in fields(AnalyzerConfig)}
    unknown = sorted(set(raw) - valid_keys)
    if unknown:
        raise SystemExit(f"unknown config keys in {path}: {', '.join(unknown)}")
    cfg = AnalyzerConfig(**raw)
    if not isinstance(cfg.max_events, int) or isinstance(cfg.max_events, bool) or cfg.max_events < 1:
        raise SystemExit(f"config max_events must be an integer >= 1, got {cfg.max_events!r}")
    if not (0.0 <= cfg.default_threshold <= 1.0):
        raise SystemExit(f"config default_threshold must be in [0, 1], got {cfg.default_threshold!r}")
    for cls_name, thresh in cfg.class_thresholds.items():
        if not (0.0 <= thresh <= 1.0):
            raise SystemExit(f"config class_thresholds[{cls_name!r}] must be in [0, 1], got {thresh!r}")
    if cfg.rise_db < 0 or cfg.near_db < 0 or cfg.mid_db < cfg.near_db or cfg.onset_grace_s < 0 or cfg.class_delay_s < 0:
        raise SystemExit(f"invalid timing or dB thresholds in config: {path}")
    if cfg.hop_s <= 0:
        raise SystemExit(f"config hop_s must be > 0, got {cfg.hop_s!r}")
    if not isinstance(cfg.tracker_grace_hops, int) or isinstance(cfg.tracker_grace_hops, bool) or cfg.tracker_grace_hops < 0:
        raise SystemExit(f"config tracker_grace_hops must be an integer >= 0, got {cfg.tracker_grace_hops!r}")
    if cfg.track_ttl_hops is not None and (
        not isinstance(cfg.track_ttl_hops, int) or isinstance(cfg.track_ttl_hops, bool) or cfg.track_ttl_hops < 0
    ):
        raise SystemExit(f"config track_ttl_hops must be an integer >= 0, got {cfg.track_ttl_hops!r}")
    if not (0.0 < cfg.maintain_ratio <= 1.0):
        raise SystemExit(f"config maintain_ratio must be in (0, 1], got {cfg.maintain_ratio!r}")
    if not isinstance(cfg.confirm_hops, int) or isinstance(cfg.confirm_hops, bool) or cfg.confirm_hops < 1:
        raise SystemExit(f"config confirm_hops must be an integer >= 1, got {cfg.confirm_hops!r}")
    if not (0.0 <= cfg.confirm_threshold <= 1.0):
        raise SystemExit(f"config confirm_threshold must be in [0, 1], got {cfg.confirm_threshold!r}")
    if not isinstance(cfg.stream_median_hops, int) or isinstance(cfg.stream_median_hops, bool) or cfg.stream_median_hops < 1:
        raise SystemExit(f"config stream_median_hops must be an integer >= 1, got {cfg.stream_median_hops!r}")
    if not isinstance(cfg.stream_causal_frames, int) or isinstance(cfg.stream_causal_frames, bool) or cfg.stream_causal_frames < 0:
        raise SystemExit(f"config stream_causal_frames must be an integer >= 0, got {cfg.stream_causal_frames!r}")
    if not (0.0 < cfg.stream_hysteresis_ratio <= 1.0):
        raise SystemExit(f"config stream_hysteresis_ratio must be in (0, 1], got {cfg.stream_hysteresis_ratio!r}")
    if not (0.0 <= cfg.stream_sad_threshold <= 1.0):
        raise SystemExit(f"config stream_sad_threshold must be in [0, 1], got {cfg.stream_sad_threshold!r}")
    return cfg


def parse_ports(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise SystemExit("invalid --ports: at least one UDP port is required")
    ports: list[int] = []
    for p in parts:
        try:
            port = int(p)
        except ValueError as exc:
            raise SystemExit(f"invalid --ports entry {p!r}") from exc
        if not (1 <= port <= 65535):
            raise SystemExit(f"UDP port out of range 1..65535: {port}")
        ports.append(port)
    return ports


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


def _iter_loopback_queued(stop: threading.Event, max_blocks: int = 128):
    """Capture WASAPI loopback blocks on a daemon thread so slow inference never stalls PortAudio."""
    q: queue.Queue = queue.Queue(maxsize=max_blocks)
    dropped = 0
    last_warn = 0.0

    def _worker() -> None:
        nonlocal dropped, last_warn
        try:
            for item in LoopbackSource(stop_event=stop):
                if stop.is_set():
                    break
                if q.full():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    dropped += 1
                    now = time.perf_counter()
                    if now - last_warn >= 5.0:
                        print(f"halo_analyzer: capture queue full, dropped {dropped} blocks", file=sys.stderr)
                        last_warn = now
                try:
                    q.put_nowait(item)
                except queue.Full:
                    pass
        finally:
            while not stop.is_set():
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass

    thread = threading.Thread(target=_worker, name="loopback-capture", daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            yield item
    finally:
        stop.set()
        thread.join(timeout=1.0)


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
    ap.add_argument("--classifier", default="auto")
    ap.add_argument("--spatial", default="gcc_phat", help="spatial adapter name, or none")
    ap.add_argument("--modeleval", type=Path, default=HERE.parents[2] / "HaloOverlay" / "training")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ports", default="47800")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--hop", type=float, default=None, help="analysis hop in seconds (overrides config hop_s)")
    ap.add_argument("--neural-sep", action="store_true", help="enable Stage 2 neural 3-stem sound separation")
    ap.add_argument("--jss", action="store_true", help="enable Joint Separation-SED (#4B) separator+classifier")
    ap.add_argument("--streaming", action="store_true", help="enable end-to-end streaming mode (#4A, median+hysteresis)")
    ap.add_argument("--causal-frames", type=int, default=None, help="trailing 50ms SELD frames when streaming (e.g. 4 = 200ms)")
    ap.add_argument("--spatial-tse", action="store_true", help="enable neural SpatialTSE target extraction for overlapping stereo")
    ap.add_argument("--direction-first", action="store_true", help="emit neutral direction marker before class confirmation")
    ap.add_argument("--no-warmup", action="store_true", help="skip dummy startup inference warmup")
    args = ap.parse_args(argv)

    if args.input != "loopback":
        problem = input_error(Path(args.input))
        if problem is not None:
            print(f"halo_analyzer: {problem}", file=sys.stderr)
            return 2

    config = load_config(args.config)
    if args.neural_sep or args.jss:
        config.neural_separation = True
    if args.streaming:
        config.streaming_mode = True
    if args.spatial_tse:
        config.spatial_tse = True
    if args.direction_first:
        config.direction_first = True
    if args.causal_frames is not None:
        if args.causal_frames < 0:
            raise SystemExit(f"invalid --causal-frames: must be >= 0, got {args.causal_frames!r}")
        config.stream_causal_frames = int(args.causal_frames)
    if args.hop is not None:
        if args.hop <= 0:
            raise SystemExit(f"invalid --hop: must be > 0, got {args.hop!r}")
        config.hop_s = float(args.hop)
    ports = parse_ports(args.ports)
    device = resolve_device(args.device)
    classifier_name = resolve_classifier(args.classifier, device)
    classifier = load_adapter(classifier_name, args.modeleval, device)
    if args.spatial == "none":
        spatial = None
    elif args.spatial == classifier_name:
        spatial = classifier  # one model for class and direction, loaded once
    else:
        spatial = load_adapter(args.spatial, args.modeleval, device)
    if not args.no_warmup:
        warmup_models(classifier, spatial)
    separator = None
    if args.jss:
        from .models.jss_separator import JointSeparatorSED

        try:
            separator = JointSeparatorSED(device=device)
            separator.separate(np.zeros((48000, 2), np.float32), 48000)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            print(f"halo_analyzer: JSS unavailable ({exc}); falling back to NeuralSeparator", file=sys.stderr)
            from .models.neural_separator import NeuralSeparator

            separator = NeuralSeparator(device=device)
            separator.separate(np.zeros((48000, 2), np.float32), 48000)
    elif config.neural_separation:
        from .models.neural_separator import NeuralSeparator

        separator = NeuralSeparator(device=device)
        separator.separate(np.zeros((48000, 2), np.float32), 48000)
    tse = None
    if config.spatial_tse:
        from .models.spatial_tse import Adapter as SpatialTSEAdapter

        try:
            tse = SpatialTSEAdapter(device=device)
            tse.extract_batch(np.zeros((48000, 2), np.float32), 48000, [0.0])
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            print(f"halo_analyzer: SpatialTSE unavailable ({exc}); falling back to DSP separate_stereo_tf", file=sys.stderr)
            tse = None
    analyzer = Analyzer(classifier, spatial, None if spatial is None else args.spatial, config, separator=separator, tse=tse)
    stop = threading.Event()
    source = _iter_loopback_queued(stop) if args.input == "loopback" else FileSource(Path(args.input))
    windower = Windower(hop_s=config.hop_s)
    with Sender(ports) as sender:
        try:
            process_stream(source, windower, analyzer, sender, rewind_s=float("inf") if args.input == "loopback" else None)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
