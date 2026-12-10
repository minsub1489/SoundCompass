"""Synthetic game-audio scenes with known (class, azimuth, elevation, distance), rendered binaurally by Steam Audio.

  .venv/Scripts/python gen_scenes.py [--n 600] [--seed 1234] [--jobs 8] [--out data]

Writes <out>/scenes/scene_NNNNN.wav (stereo, 48 kHz, PCM_24) and one label table <out>/labels.csv
(one row per event; scene-level axes repeated on each row). Every scene uses its own RNG seeded by
(seed, index), so any scene can be regenerated alone and the set does not depend on --jobs.

Difficulty axes (cycled so every combination is covered):
  condition : single | bg (background/music at an SNR) | multi (2-3 simultaneous events, optional bg)
  acoustics : dry (no distance falloff, no air absorption, no room) | atten (inverse distance + air absorption)
              | room (atten + room reverb) | occluded (room + a wooden wall between source and listener)
Azimuth: 0 = front, +90 = right, +-180 = behind (Steam Audio polar convention). Distance bins: near <5 m,
mid 5-15 m, far >=15 m (same as the halo range rings).
Renderer: the steam-audio-spatialize skill (HRTF binaural). --layout 7.1 renders each source straight ahead
(same distance, air absorption, room and wall), down-mixes it to mono and pans it pairwise (constant power) onto the
Windows 7.1 layout at its azimuth; stereo beds are spread over the left and right speakers.
shortcut: in 7.1 the reverb is panned with the source instead of arriving from the room; fine for azimuth tests.
"""
import argparse
import csv
import functools
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
SKILL = Path(os.environ.get("STEAM_AUDIO_SKILL", Path.home() / ".claude/skills/steam-audio-spatialize/scripts"))
sys.path.insert(0, str(SKILL))
from renderer import render  # noqa: E402
from scene_model import load_mono  # noqa: E402

SR = 48000
LAYOUT = os.environ.get("HALO_LAYOUT", "binaural")  # set by --layout before the worker pool starts
# Windows 7.1 channel order -> azimuth (0 front, +90 right); LFE has none.
LAYOUT_71 = {0: -30.0, 1: 30.0, 2: 0.0, 3: None, 4: -150.0, 5: 150.0, 6: -90.0, 7: 90.0}
CHANNELS = 8 if LAYOUT == "7.1" else 2
SOFA = HERE / "hrtf" / "sadie_h12.sofa"  # layout "sadie": a measured human HRTF instead of Steam Audio's default


def pan_71(mono, az):
    """(n,) -> (n, 8): sin/cos panning between the two speakers either side of az."""
    speakers = sorted((a, c) for c, a in LAYOUT_71.items() if a is not None)
    out = np.zeros((len(mono), 8), np.float32)
    for k, (a0, c0) in enumerate(speakers):
        a1, c1 = speakers[(k + 1) % len(speakers)]
        span = (a1 - a0) % 360.0 or 360.0
        offset = (az - a0) % 360.0
        if offset <= span:
            t = offset / span * (np.pi / 2)
            out[:, c0] += mono * np.cos(t)
            out[:, c1] += mono * np.sin(t)
            return out
    raise ValueError(az)


def spread_71(stereo):
    """Unspatialised stereo bed -> left speakers get L, right speakers get R, same total power."""
    out = np.zeros((len(stereo), 8), np.float32)
    for c in (0, 4, 6):
        out[:, c] = stereo[:, 0] / math.sqrt(3)
    for c in (1, 5, 7):
        out[:, c] = stereo[:, 1] / math.sqrt(3)
    return out
SCENE_S = 4.5
MAX_EVENT_S = 3.0
REF_RMS_DBFS = -26.0  # every dry clip is normalised to this active-RMS level at 1 m before spatialisation
SOUNDTEST = HERE / "SoundTestSetup"
DIST_BINS = {"near": (1.0, 5.0), "mid": (5.0, 15.0), "far": (15.0, 34.0)}

# HaloOverlay/training/SoundTestSetup/wav manifest category -> evaluation class (None = background only)
CATEGORY_TO_CLASS = {
    "Gunshot": "Gunshot", "Explosion": "Explosion", "Footstep": "Footstep", "Conversation": "Voice",
    "Dog": "Dog", "Door": "Door", "Alarm": "Alarm", "Item": "Item", "Throw": None,
    "GlassBreak": "GlassBreak", "Fire": "Fire", "Upstairs": "Impact", "Ambience": None,
}
# Throw mixes different sounds, so it is classed per file (Throwable split, 2026-11-26)
FILE_TO_CLASS = {
    "SW_Throw_PinPull": "MetalHit", "SW_Throw_Whoosh": "Whoosh", "SW_Throw_Bounce_1": "MetalHit",
    "SW_Throw_Bounce_2": "MetalHit", "SW_Throw_Bounce_3": "MetalHit", "SW_Throw_SmokeHiss": "Hiss",
}
LOOP_TO_CLASS = {
    "SW_Loop_Conversation": "Voice", "SW_Loop_Noise_PoliceSiren": "Alarm", "SW_Loop_Noise_AlarmClock": "Alarm",
    "SW_Loop_Noise_Helicopter": "Vehicle", "SW_Loop_Throw_FireBurning": "Fire",
}
EXTRA_RELOAD = {"647557", "386777", "363168", "674742", "725397", "674748", "432141", "460855", "432139", "150500"}
BG_FILES = {
    "ambience": ["Loops/SW_Loop_Ambience_RainTraffic.wav", "OneShots/Ambience/SW_Ambience_RainCity.wav",
                 "Loops/SW_Loop_Noise_TrafficHorns.wav"],
    "crowd": ["Loops/SW_Loop_Noise_CrowdDense.wav", "Loops/SW_Loop_Noise_CrowdWalla.wav"],
    "interferer": ["Loops/SW_Loop_Noise_Jackhammer.wav"],
}
ACOUSTICS = ["dry", "atten", "room", "occluded"]
CONDITIONS = ["single", "bg", "multi"]
WOOD = "wood"


TRAIN_SFX = HERE / "train_sfx"


@functools.lru_cache(maxsize=None)
def catalog(name="test"):
    """List of (class, path) for every target clip. test = the evaluation clips (SoundTestSetup + extra_sfx);
    train / val = the matching split of train_sfx/manifest.csv (collect_sfx.py), disjoint from test sources."""
    if name != "test":  # train / val / test2 (held-out human-labelled recordings) from the manifest
        split = "test" if name == "test2" else name
        with open(TRAIN_SFX / "manifest.csv", encoding="utf-8") as f:
            return tuple((r["cls"], str(TRAIN_SFX / r["file"])) for r in csv.DictReader(f) if r["split"] == split)
    items = []
    man = json.loads((SOUNDTEST / "wav/manifest.json").read_text(encoding="utf-8"))
    for e in man["oneshots"]:
        cls = FILE_TO_CLASS.get(Path(e["file"]).stem) or CATEGORY_TO_CLASS[e["category"]]
        if cls:
            items.append((cls, str(SOUNDTEST / "wav" / e["file"])))
    for e in man["loops"]:
        cls = LOOP_TO_CLASS.get(Path(e["file"]).stem)
        if cls:
            items.append((cls, str(SOUNDTEST / "wav" / e["file"])))
    credits = json.loads((HERE / "extra_sfx/credits_freesound.json").read_text(encoding="utf-8"))
    for sid, c in credits.items():
        items.append(("Reload" if sid in EXTRA_RELOAD else "Vehicle", str(HERE / "extra_sfx" / c["file"])))
    return tuple(items)


CLASSES = sorted({c for c, _ in catalog()})


@functools.lru_cache(maxsize=None)
def bg_pool(name):
    """Background files per kind. Training/validation use ESC-50 non-target categories (even/odd files)."""
    if name == "test":
        return {k: [str(SOUNDTEST / "wav" / f) for f in v] for k, v in BG_FILES.items()}
    bg = json.loads((TRAIN_SFX / "esc50_bg.json").read_text(encoding="utf-8"))
    part = 0 if name == "train" else 1  # val and test2 share the held-out half of the backgrounds
    return {k: [str(TRAIN_SFX / f) for i, f in enumerate(sorted(v)) if i % 2 == part] for k, v in bg.items()}


def active_rms(x):
    """RMS over 20 ms frames within 30 dB of the loudest frame (ignores silence)."""
    n = 960
    fr = x[: len(x) // n * n].reshape(-1, n) if len(x) >= n else x[None, :]
    e = np.mean(fr.astype(np.float64) ** 2, axis=1)
    keep = e >= e.max() * 1e-3
    return float(np.sqrt(e[keep].mean()) + 1e-12)


def first_active(x):
    """Sample index where the clip first reaches -30 dB of its peak (so onsets mean the audible start)."""
    idx = np.flatnonzero(np.abs(x) >= np.abs(x).max() * 10 ** (-30 / 20))
    return int(idx[0]) if idx.size else 0


_clip_cache = {}


def dry_clip(path, rng, max_s):
    """Mono clip at SR, trimmed to its audible start, a random excerpt for long files, normalised to REF_RMS."""
    if path not in _clip_cache:
        _clip_cache[path] = load_mono(path, SR)
    x = _clip_cache[path]
    x = x[first_active(x):]
    n = int(max_s * SR)
    if len(x) > 2 * n:  # long loops: random excerpt
        s = int(rng.integers(0, len(x) - n))
        x = x[s:]
        x = x[first_active(x):]
    x = x[:n].astype(np.float64)
    fade = min(len(x), int(0.02 * SR))
    x[-fade:] *= np.linspace(1, 0, fade)
    gain = 10 ** (REF_RMS_DBFS / 20) / active_rms(x) * 10 ** (rng.uniform(-3, 3) / 20)
    return (x * gain).astype(np.float32)


def room_for(dist):
    """Indoor room for near/mid sources, a large damped courtyard-like space for far ones."""
    if dist < 9.0:
        size = [20.0, 4.0, 20.0]
        mat = {"absorption": [0.30, 0.35, 0.40], "scattering": 0.5, "transmission": [0.01, 0.005, 0.002]}
    else:
        size = [72.0, 20.0, 72.0]
        mat = {"absorption": [0.60, 0.65, 0.70], "scattering": 0.6, "transmission": [0.01, 0.005, 0.002]}
    return size, mat


def clamp_elevation(el, dist, room_h, ear=1.6, margin=0.3):
    lo = math.degrees(math.asin(max(-1.0, (margin - ear) / dist)))
    hi = math.degrees(math.asin(min(1.0, (room_h - margin - ear) / dist)))
    return float(np.clip(el, lo, hi))


def wall_between(az, dist, room_h):
    """A 6 m wide floor-to-ceiling wooden plane, perpendicular to the source direction, halfway to the source."""
    a = math.radians(az)
    fwd = np.array([math.sin(a), 0.0, -math.cos(a)])  # +X right, -Z forward
    side = np.array([math.cos(a), 0.0, math.sin(a)])
    c = np.array([0.0, 0.0, 0.0]) + fwd * (dist * 0.5)
    p = [c - side * 3, c + side * 3]
    corners = [[*p[0][:1], 0.0, p[0][2]], [*p[1][:1], 0.0, p[1][2]], [*p[1][:1], room_h, p[1][2]], [*p[0][:1], room_h, p[0][2]]]
    return {"type": "plane", "corners": [[float(v) for v in q] for q in corners], "material": WOOD}


def spatialize(mono, acoustics, az, el, dist, start_s, workdir, tag):
    """Render one mono stem. Returns ((N, CHANNELS) float32, used elevation, report source dict)."""
    if LAYOUT == "7.1":
        out, el, rep = spatialize_binaural(mono, acoustics, 0.0, el, dist, start_s, workdir, tag)
        return pan_71(out.mean(axis=1), az), el, rep
    if LAYOUT == "pan":  # stereo amplitude panning, no ITD and no front/back cue (what the PUBG recordings show)
        out, el, rep = spatialize_binaural(mono, acoustics, 0.0, el, dist, start_s, workdir, tag)
        return pan_stereo(out.mean(axis=1), az), el, rep
    return spatialize_binaural(mono, acoustics, az, el, dist, start_s, workdir, tag)


def pan_stereo(mono, az):
    """(n,) -> (n, 2) constant-power pan by the lateral angle: sin(az) = -1 left .. +1 right."""
    t = (np.sin(np.radians(az)) + 1) * np.pi / 4
    return np.stack([mono * np.cos(t), mono * np.sin(t)], axis=1).astype(np.float32)


def spatialize_binaural(mono, acoustics, az, el, dist, start_s, workdir, tag):
    """Render one mono stem through Steam Audio. Returns (stereo (N, 2) float32, used elevation, report source dict)."""
    clip_path = workdir / f"{tag}.wav"
    sf.write(str(clip_path), mono, SR, subtype="FLOAT")
    src = {"name": tag, "file": str(clip_path), "start": start_s}
    scene = {"output": {"sample_rate": SR, "duration": SCENE_S, "tail_s": 0.0, "peak_limit_dbfs": None},
             "listener": {"position": [0, 0, 0], "yaw": 0}, "sources": [src]}
    if LAYOUT == "sadie":
        scene["engine"] = {"hrtf": {"sofa": str(SOFA)}}
    if acoustics == "dry":
        src.update(distance_model={"type": "none"}, air_absorption=False)
    if acoustics in ("room", "occluded"):
        size, mat = room_for(dist)
        el = clamp_elevation(el, dist, size[1])
        scene["listener"]["position"] = [0, 1.6, 0]
        meshes = [{"type": "room", "center": [0, size[1] / 2, 0], "size": size, "material": mat}]
        if acoustics == "occluded":
            meshes.append(wall_between(az, dist, size[1]))
        scene["scene"] = {"meshes": meshes, "reflections": {"enabled": True, "gain_db": -12, "rays": 4096}}
    src["polar"] = {"azimuth": az, "elevation": el, "distance": dist}
    out, sr, rep = render(scene, workdir, progress=False)
    clip_path.unlink()
    out = out.T
    n = int(SCENE_S * SR)
    out = np.pad(out, ((0, max(0, n - len(out))), (0, 0)))[:n]
    return out.astype(np.float32), el, rep["sources"][0]


def synth_music(rng, n):
    """Non-diegetic stereo BGM stand-in: a looping 4-chord pad + bass + soft kick (procedural, no licence issue)."""
    t = np.arange(n) / SR
    root = 110.0 * 2 ** (rng.integers(0, 12) / 12)
    bpm = rng.uniform(80, 130)
    bar = 4 * 60 / bpm
    prog = [[0, 4, 7], [9, 12, 16], [5, 9, 12], [7, 11, 14]]
    chord = np.array([prog[int(tt // bar) % 4] for tt in t[:: SR // 100]])
    chord = np.repeat(chord, SR // 100, axis=0)[:n]
    L = np.zeros(n)
    R = np.zeros(n)
    for k in range(3):
        f = root * 2 ** (chord[:, k] / 12)
        ph = 2 * np.pi * np.cumsum(f) / SR
        v = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.15 * np.sin(3 * ph)
        L += v * (1.0 - 0.25 * k)
        R += v * (0.5 + 0.25 * k)
    bass = np.sin(2 * np.pi * np.cumsum(root / 2 * 2 ** (chord[:, 0] / 12)) / SR)
    beat = 60 / bpm
    env = np.exp(-((t % beat) / 0.08))
    kick = np.sin(2 * np.pi * 55 * (t % beat)) * env
    y = np.stack([L + bass + 2 * kick, R + bass + 2 * kick], axis=1)
    return (y / np.abs(y).max() * 0.3).astype(np.float32)


def bed(stereo):
    return spread_71(stereo) if LAYOUT == "7.1" else stereo


def make_background(rng, kind, workdir, tag, pool):
    n = int(SCENE_S * SR)
    if kind == "music":
        return bed(synth_music(rng, n))
    if kind == "crowd" and "crowd" not in pool:  # training pools have no crowd: use a diffuse ambience instead
        kind = "diffuse"
    if kind == "ambience" and "crowd" not in pool:  # ESC-50 ambience is mono: spread it around the listener
        kind = "diffuse"
    if kind == "diffuse":
        f = pool["ambience"][rng.integers(len(pool["ambience"]))]
        y = np.zeros((n, CHANNELS), np.float32)
        for k, az in enumerate((45, 135, -135, -45)):
            y += spatialize(dry_clip(f, rng, SCENE_S), "atten", az, 0.0, 6.0, 0.0, workdir, f"{tag}_d{k}")[0]
        return y
    if kind == "ambience":  # stereo bed used as-is (games play ambience beds unspatialised)
        f = pool["ambience"][rng.integers(len(pool["ambience"]))]
        x, fsr = sf.read(str(f), dtype="float32", always_2d=True)
        assert fsr == SR, f
        x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
        s = int(rng.integers(0, max(1, len(x) - n)))
        return bed(x[s:s + n])
    if kind == "crowd":  # four decorrelated excerpts around the listener = diffuse crowd
        f = pool["crowd"][rng.integers(len(pool["crowd"]))]
        y = np.zeros((n, CHANNELS), np.float32)
        for k, az in enumerate((45, 135, -135, -45)):
            y += spatialize(dry_clip(f, rng, SCENE_S), "atten", az, 0.0, 6.0, 0.0, workdir, f"{tag}_c{k}")[0]
        return y
    if kind == "interferer":  # a point source the models should ignore (no label)
        files = pool["interferer"]
        f = files[rng.integers(len(files))] if len(files) > 1 else files[0]  # no extra draw: keeps the test set as generated
        return spatialize(dry_clip(f, rng, SCENE_S), "atten", float(rng.uniform(-180, 180)), 0.0,
                          float(rng.uniform(4, 20)), 0.0, workdir, f"{tag}_i")[0]
    raise ValueError(kind)


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def sample_events(rng, i, condition, by_class):
    """List of (class, path) for this scene; single/bg scenes cycle through classes for balance."""
    if condition != "multi":  # one class per block of conditions x acoustics, so every class meets every combination
        cls = CLASSES[(i // (len(CONDITIONS) * len(ACOUSTICS))) % len(CLASSES)]
        paths = by_class[cls]
        return [(cls, paths[rng.integers(len(paths))])]
    k = int(rng.integers(2, 4))
    picked = rng.choice(len(CLASSES), size=k, replace=False)
    return [(CLASSES[c], by_class[CLASSES[c]][rng.integers(len(by_class[CLASSES[c]]))]) for c in picked]


def sample_azimuths(rng, k, min_sep=40.0):
    while True:
        az = rng.uniform(-180, 180, size=k)
        if k == 1 or all(abs(wrap180(a - b)) >= min_sep for j, a in enumerate(az) for b in az[j + 1:]):
            return [float(a) for a in az]


def make_scene(args):
    i, seed, out_dir, cat = args
    rng = np.random.default_rng([seed, i])
    by_class = {}
    for c, p in catalog(cat):
        by_class.setdefault(c, []).append(p)
    condition = CONDITIONS[i % len(CONDITIONS)]
    acoustics = ACOUSTICS[(i // len(CONDITIONS)) % len(ACOUSTICS)]
    events = sample_events(rng, i, condition, by_class)
    azs = sample_azimuths(rng, len(events))
    workdir = Path(out_dir) / "_work"
    workdir.mkdir(parents=True, exist_ok=True)
    tag = f"s{i:05d}"
    t0 = float(rng.uniform(0.3, 0.8))
    mix = np.zeros((int(SCENE_S * SR), CHANNELS), np.float32)
    rows = []
    for j, ((cls, path), az) in enumerate(zip(events, azs)):
        bin_name = list(DIST_BINS)[int(rng.integers(3))]
        dist = float(rng.uniform(*DIST_BINS[bin_name]))
        el = float(np.clip(rng.normal(0, 12), -30, 45))
        start = t0 if j == 0 else t0 + float(rng.uniform(0.0, 0.4))
        mono = dry_clip(path, rng, MAX_EVENT_S)
        stem, el, rep = spatialize(mono, acoustics, az, el, dist, start, workdir, f"{tag}_e{j}")
        mix += stem
        rows.append(dict(cls=cls, file=Path(path).name, azimuth=round(az, 2), elevation=round(el, 2),
                         distance=round(dist, 3), dist_bin=bin_name, onset=round(start, 3),
                         offset=round(start + len(mono) / SR, 3), side_check=rep.get("side_check")))
    bg_type, snr = "none", None
    if condition == "bg" or (condition == "multi" and rng.random() < 0.5):
        bg_type = ["music", "ambience", "crowd", "interferer"][int(rng.integers(4))]
        snr = float([20, 10, 5, 0, -5][int(rng.integers(5))]) if condition == "bg" else 10.0
        bg = make_background(rng, bg_type, workdir, tag, bg_pool(cat))
        a, b = int(rows[0]["onset"] * SR), int(min(SCENE_S, max(r["offset"] for r in rows)) * SR)
        p_ev = float(np.mean(mix[a:b].astype(np.float64) ** 2))
        p_bg = float(np.mean(bg[a:b].astype(np.float64) ** 2)) + 1e-20
        mix += bg * math.sqrt(p_ev / p_bg / 10 ** (snr / 10))
    peak = float(np.abs(mix).max())
    master_db = 0.0
    if peak > 10 ** (-1 / 20):  # fixed master level, only pulled down when it would clip (recorded)
        master_db = 20 * math.log10(10 ** (-1 / 20) / peak)
        mix *= 10 ** (master_db / 20)
    name = f"scene_{i:05d}.wav"
    sf.write(str(Path(out_dir) / "scenes" / name), mix, SR, subtype="PCM_24")
    common = dict(scene=i, wav=f"scenes/{name}", condition=condition, acoustics=acoustics, bg_type=bg_type,
                  snr_db="inf" if snr is None else snr, n_events=len(rows), master_gain_db=round(master_db, 2))
    return [dict(common, event=j, **r) for j, r in enumerate(rows)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=600, help="number of scenes (multiple of 12 covers every condition x acoustics)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--catalog", default="test", choices=["test", "train", "val", "test2"],
                    help="which clips to use: test = evaluation clips, train/val = train_sfx/manifest.csv split")
    ap.add_argument("--layout", default="binaural", choices=["binaural", "7.1", "sadie", "pan"],
                    help="binaural = Steam Audio default HRTF, sadie = SADIE H12 HRTF, pan = stereo amplitude panning")
    a = ap.parse_args(argv)
    global LAYOUT, CHANNELS
    os.environ["HALO_LAYOUT"] = LAYOUT = a.layout  # spawned workers re-import the module and read it
    CHANNELS = 8 if LAYOUT == "7.1" else 2
    out = Path(a.out)
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    missing = {c for c, _ in catalog(a.catalog)} ^ set(CLASSES)
    assert not missing, f"catalog {a.catalog} classes differ from the evaluation classes: {missing}"
    tasks = [(i, a.seed, str(out), a.catalog) for i in range(a.n)]
    rows = []
    with Pool(a.jobs) as pool:
        for k, r in enumerate(pool.imap(make_scene, tasks)):
            rows += r
            if (k + 1) % 50 == 0 or k + 1 == a.n:
                print(f"{k + 1}/{a.n} scenes", flush=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps(dict(seed=a.seed, n=a.n, catalog=a.catalog, sr=SR, scene_s=SCENE_S, classes=CLASSES,
                                                   dist_bins=DIST_BINS, ref_rms_dbfs=REF_RMS_DBFS,
                                                   renderer={"binaural": "steam-audio-spatialize (default HRTF binaural)",
                                                             "sadie": "steam-audio-spatialize (SADIE H12 HRTF binaural)",
                                                             "pan": "steam-audio front render + stereo constant-power panning",
                                                             "7.1": "steam-audio front render + 7.1 pairwise panning"}[LAYOUT]), indent=1))
    try:
        (out / "_work").rmdir()
    except OSError:
        pass
    bad = sum(1 for r in rows if r["side_check"] is False)
    print(f"wrote {len(rows)} events in {a.n} scenes -> {out / 'labels.csv'} (renderer side-check mismatches: {bad})")


if __name__ == "__main__":
    main()
