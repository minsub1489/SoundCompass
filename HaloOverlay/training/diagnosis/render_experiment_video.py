"""Render a 1080p 30fps experiment demo video comparing 2ch Stereo SELD vs 7.1 Surround Hybrid
against Unreal Engine Ground Truth on real 8-channel loopback audio.

Outputs:
  - Docs/media/experiment_demo_71_vs_stereo.mp4 (1920x1080, H.264 + AAC)
  - Docs/media/experiment_demo_poster.png       (1920x1080 active peak frame)
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
ANALYZER_PKG = REPO_ROOT / "HaloOverlay" / "analyzer"
if str(ANALYZER_PKG) not in sys.path:
    sys.path.insert(0, str(ANALYZER_PKG))

from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

EVAL_DIR = REPO_ROOT / "HaloOverlay" / "training"
TEST_DIR = EVAL_DIR / "diagnosis" / "surround71" / "collect_test"
WAV_PATH = TEST_DIR / "loopback.wav"
WAV_META = TEST_DIR / "loopback.wav.json"
JSONL_PATH = TEST_DIR / "session.jsonl"
ICONS_DIR = REPO_ROOT / "HaloOverlay" / "overlay" / "icons"

OUT_DIR = REPO_ROOT / "Docs" / "media"
OUT_MP4 = OUT_DIR / "experiment_demo_71_vs_stereo.mp4"
OUT_POSTER = OUT_DIR / "experiment_demo_poster.png"
OUT_METRICS = OUT_DIR / "experiment_demo_metrics.json"

CLS_TO_ICON = {
    "Gunshot": "Bullet",
    "Explosion": "Grenade",
    "Footstep": "Footprint",
    "Throwable": "Throw",
    "Vehicle": "Wheel",
}

WIDTH, HEIGHT = 1920, 1080
FPS = 30
HOP_S = 0.05
WINDOW_S = 1.0
SEG_DUR_S = 25.0
WARMUP_AUDIO_S = 2.0

BG_DARK = (11, 25, 44)         # #0B192C Deep Navy (Brand Theme)
CARD_BG = (17, 34, 58)        # #11223A Card Surface
CARD_BORDER = (34, 62, 98)    # #223E62 Clean Border
TEXT_MAIN = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
ACCENT_BLUE = (46, 111, 179)  # #2E6FB3 Slate Blue
ACCENT_GREEN = (16, 185, 129) # #10B981 Signature Emerald
ACCENT_TEAL = (14, 138, 115)  # #0E8A73 Dark Emerald
ACCENT_ORANGE = (249, 115, 22)
ACCENT_RED = (224, 90, 71)    # #E05A47 Coral Warning
ACCENT_YELLOW = (250, 204, 21)
GT_COLOR = (241, 245, 249)

CLS_COLORS = {
    "Gunshot": (239, 68, 68),
    "Explosion": (249, 115, 22),
    "Footstep": (56, 189, 248),
    "Door": (168, 85, 247),
    "Voice": (34, 197, 94),
    "Alarm": (250, 204, 21),
    "GlassBreak": (94, 234, 212),
    "Reload": (129, 140, 248),
    "Throwable": (244, 114, 182),
    "Vehicle": (251, 146, 60),
    "Dog": (217, 119, 6),
    "Fire": (234, 88, 12),
    "Impact": (148, 163, 184),
    "Item": (74, 222, 128),
    "Other": (148, 163, 184),
    "Unknown": (148, 163, 184),
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [r"C:\Windows\Fonts\malgunbd.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\malgun.ttf", r"C:\Windows\Fonts\segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def load_ue_frames() -> tuple[float, list[tuple[float, list[dict]]]]:
    meta = json.loads(WAV_META.read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    frames: list[tuple[float, list[dict]]] = []
    with JSONL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msg = row.get("msg") or {}
            if msg.get("src") != "ue":
                continue
            rel_t = float(row["recv"]) - t0
            evs = msg.get("events", [])
            frames.append((rel_t, evs))
    frames.sort(key=lambda x: x[0])
    return t0, frames


def find_best_segment(frames: list[tuple[float, list[dict]]], total_dur: float) -> float:
    best_t = 60.0
    best_score = -1.0
    for start in np.arange(10.0, max(11.0, total_dur - SEG_DUR_S - 2.0), 1.0):
        end = start + SEG_DUR_S
        sub = [evs for t, evs in frames if start <= t <= end and evs]
        if not sub:
            continue
        classes = set()
        rear_hits = 0
        front_hits = 0
        total_evs = 0
        for evs in sub:
            for e in evs:
                classes.add(e.get("cls", ""))
                az = float(e.get("az", 0.0))
                total_evs += 1
                if abs(az) > 105.0:
                    rear_hits += 1
                elif abs(az) < 75.0:
                    front_hits += 1
        if rear_hits == 0 or front_hits == 0:
            continue
        score = len(classes) * 20.0 + min(rear_hits, front_hits) * 0.25 + total_evs * 0.05
        if score > best_score:
            best_score = score
            best_t = float(start)
    return best_t


def downmix_71_to_stereo(audio8: np.ndarray) -> np.ndarray:
    # 7.1 order: 0 FL, 1 FR, 2 C, 3 LFE, 4 BL, 5 BR, 6 SL, 7 SR
    fl = audio8[:, 0]
    fr = audio8[:, 1]
    c = audio8[:, 2]
    lfe = audio8[:, 3]
    bl = audio8[:, 4]
    br = audio8[:, 5]
    sl = audio8[:, 6]
    sr = audio8[:, 7]
    left = fl + 0.707 * c + 0.35 * lfe + 0.707 * sl + 0.55 * bl
    right = fr + 0.707 * c + 0.35 * lfe + 0.707 * sr + 0.55 * br
    st = np.stack([left, right], axis=1).astype(np.float32)
    return np.clip(st * 0.65, -0.98, 0.98)


def load_icons() -> dict[str, Image.Image]:
    icons: dict[str, Image.Image] = {}
    if not ICONS_DIR.is_dir():
        return icons
    raw = {}
    for png in ICONS_DIR.glob("*.png"):
        raw[png.stem] = Image.open(png).convert("RGBA").resize((30, 30), Image.Resampling.LANCZOS)
    for stem, im in raw.items():
        icons[stem] = im
    for cls_name, stem in CLS_TO_ICON.items():
        if stem in raw:
            icons[cls_name] = raw[stem]
    return icons


def tint_icon(icon: Image.Image, color: tuple[int, int, int], alpha: float) -> Image.Image:
    r, g, b = color
    arr = np.array(icon, dtype=np.float32)
    mask = arr[..., 3] / 255.0
    out = np.zeros_like(arr, dtype=np.uint8)
    out[..., 0] = r
    out[..., 1] = g
    out[..., 2] = b
    out[..., 3] = np.clip(mask * alpha * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def _run_single_pipeline(adapter_name: str, cfg: AnalyzerConfig, audio: np.ndarray, sr: int,
                         t_seg_start: float, use_cuda_graph: bool = True) -> list[dict]:
    if adapter_name == "head_strong_hybrid_seld":
        from halo_analyzer.models.head_strong_hybrid_seld import Adapter
        model = Adapter(device="cuda", use_cuda_graph=use_cuda_graph)
    else:
        from halo_analyzer.models.head_surround71_hybrid import Adapter
        model = Adapter(device="cuda", use_cuda_graph=use_cuda_graph)
    an = Analyzer(model, model, adapter_name, cfg)

    win_n = int(round(WINDOW_S * sr))
    hop_n = int(round(HOP_S * sr))
    n_ch = audio.shape[1]
    _ = an.process(np.zeros((win_n, n_ch), np.float32), sr, -1.0)
    an.tracker.clear()

    total_s = WARMUP_AUDIO_S + SEG_DUR_S
    n_hops = int(round(total_s / HOP_S))
    rows = []
    for k in range(n_hops):
        end_idx = win_n + k * hop_n
        if end_idx > len(audio):
            break
        w = audio[end_idx - win_n : end_idx]
        t_rel_seg = (end_idx / sr) - (WARMUP_AUDIO_S + WINDOW_S)
        t_abs = t_seg_start + t_rel_seg
        t0 = time.perf_counter()
        _, evs = an.process(w, sr, float(t_abs))
        ms = (time.perf_counter() - t0) * 1000.0
        if k % 100 == 0:
            print(f"  [{adapter_name}] hop {k}/{n_hops} ({ms:.1f} ms)", flush=True)
        if t_rel_seg >= -0.05:
            rows.append({
                "t_seg": float(t_rel_seg),
                "t_abs": float(t_abs),
                "evs": [
                    {
                        "id": e.id, "cls": e.cls, "conf": e.conf, "az": e.az,
                        "fb": e.fb, "dist_m": e.dist_m, "level": e.level,
                    }
                    for e in evs
                ],
                "ms": ms,
            })
    del an, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def run_inference_trace(
    audio8: np.ndarray,
    sr: int,
    t_seg_start: float,
) -> dict:
    cfg_st = AnalyzerConfig(
        fb={"head_strong_hybrid_seld": 0.0},
        hop_s=HOP_S,
        max_events=3,
        streaming_mode=True,
        stream_causal_frames=4,
        emit_pending=False,
        class_map={"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"},
    )
    cfg_71 = AnalyzerConfig(
        fb={"head_surround71_hybrid": 1.0},
        hop_s=HOP_S,
        max_events=3,
        streaming_mode=True,
        stream_causal_frames=4,
        emit_pending=False,
        subtract_surround_bg=True,
        class_map={"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"},
    )
    audio2 = downmix_71_to_stereo(audio8)
    print("Running 2ch Stereo SELD sequential trace...", flush=True)
    st_rows = _run_single_pipeline("head_strong_hybrid_seld", cfg_st, audio2, sr, t_seg_start, use_cuda_graph=False)
    print("Running 7.1 Surround Hybrid sequential trace...", flush=True)
    s71_rows = _run_single_pipeline("head_surround71_hybrid", cfg_71, audio8, sr, t_seg_start, use_cuda_graph=False)

    records = []
    for r_st, r_71 in zip(st_rows, s71_rows):
        records.append({
            "t_seg": r_st["t_seg"],
            "t_abs": r_st["t_abs"],
            "ev_st": r_st["evs"],
            "ev_71": r_71["evs"],
            "ms_st": r_st["ms"],
            "ms_71": r_71["ms"],
        })
    return {"records": records, "audio2_seg": audio2[int(round(WARMUP_AUDIO_S * sr)) :]}


class TrackDisplay:
    """Deduplicate by class (latest track wins) and keep at most top 3 active marks for clean visuals."""

    def __init__(self, hold_s: float = 0.50, fade_s: float = 0.40, max_items: int = 3):
        self.hold_s = hold_s
        self.fade_s = fade_s
        self.max_items = max_items
        self.items: dict[str, dict] = {}

    def push(self, events: list[dict], t: float) -> None:
        for e in events:
            key = e["cls"]
            self.items[key] = {"ev": e, "t": t}
        self.prune(t)

    def prune(self, t: float) -> None:
        drop = [k for k, v in self.items.items() if t - v["t"] > self.hold_s + self.fade_s]
        for k in drop:
            del self.items[k]

    def active(self, t: float) -> list[tuple[dict, float]]:
        out = []
        for v in self.items.values():
            dt = t - v["t"]
            if dt <= self.hold_s:
                alpha = 1.0
            elif dt <= self.hold_s + self.fade_s:
                alpha = max(0.0, 1.0 - (dt - self.hold_s) / self.fade_s)
            else:
                continue
            if alpha > 0.08:
                out.append((v["ev"], alpha, v["ev"]["conf"] * alpha))
        out.sort(key=lambda x: -x[2])
        return [(ev, al) for ev, al, _ in out[: self.max_items]]


def az_dist_to_xy(cx: float, cy: float, max_r: float, az_deg: float, dist_m: float | None) -> tuple[float, float]:
    d = 12.0 if dist_m is None else float(np.clip(dist_m, 2.0, 35.0))
    frac = 0.20 + 0.72 * (d / 35.0)
    r = max_r * frac
    rad = math.radians(az_deg)
    # 0 deg is UP (-y), +90 deg is RIGHT (+x)
    x = cx + r * math.sin(rad)
    y = cy - r * math.cos(rad)
    return x, y


def nearest_gt_for(t_abs: float, ue_frames: list[tuple[float, list[dict]]]) -> list[dict]:
    best = None
    best_dt = 0.15
    for ft, evs in ue_frames:
        dt = abs(ft - t_abs)
        if dt < best_dt:
            best_dt = dt
            best = evs
    return best or []


def render_video(seg_start: float, ue_frames: list[tuple[float, list[dict]]], trace: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    icons = load_icons()

    f_title = load_font(30, bold=True)
    f_sub = load_font(18, bold=False)
    f_card = load_font(22, bold=True)
    f_tag = load_font(15, bold=True)
    f_small = load_font(14, bold=False)
    f_kpi = load_font(26, bold=True)

    records = trace["records"]
    audio2_seg = trace["audio2_seg"]
    # Trim exact SEG_DUR_S audio for ffmpeg mux
    sr = 48000
    n_seg = int(round(SEG_DUR_S * sr))
    audio_out = audio2_seg[:n_seg]
    if len(audio_out) < n_seg:
        audio_out = np.pad(audio_out, ((0, n_seg - len(audio_out)), (0, 0)))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_wav = Path(tmpdir) / "seg_audio.wav"
        sf.write(str(tmp_wav), audio_out, sr, subtype="PCM_16")

        ffmpeg_log = Path(tmpdir) / "ffmpeg.log"
        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "warning",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{WIDTH}x{HEIGHT}",
            "-pix_fmt", "rgb24",
            "-r", str(FPS),
            "-i", "-",
            "-i", str(tmp_wav),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-pix_fmt", "yuv420p",
            "-profile:v", "main",
            "-crf", "22",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(OUT_MP4),
        ]
        log_fh = ffmpeg_log.open("w", encoding="utf-8")
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fh)

        disp_st = TrackDisplay()
        disp_71 = TrackDisplay()
        rec_idx = 0

        # Running stats across segment
        st_az_errs, st_cls_hits, st_fb_hits = [], [], []
        s71_az_errs, s71_cls_hits, s71_fb_hits = [], [], []
        st_lat_hist, s71_lat_hist = deque(maxlen=40), deque(maxlen=40)
        timeline_gt: list[tuple[float, str]] = []
        timeline_st: list[tuple[float, str]] = []
        timeline_71: list[tuple[float, str]] = []

        total_frames = int(round(SEG_DUR_S * FPS))
        best_poster_score = -1
        poster_img = None

        def eval_hop(evs: list[dict], gt_evs: list[dict], fold_front: bool, az_list, cls_list, fb_list):
            if not gt_evs or not evs:
                return
            for g in gt_evs:
                g_az = float(g.get("az", 0.0))
                g_cls = g.get("cls", "")
                best_e = min(evs, key=lambda e: min(abs(wrap_deg(e["az"] - g_az)),
                                                      abs(wrap_deg((180.0 - e["az"]) - g_az)) if fold_front else 999.0))
                err_direct = abs(wrap_deg(best_e["az"] - g_az))
                if fold_front:
                    err_mirror = abs(wrap_deg((180.0 - best_e["az"]) - g_az))
                    # Folded stereo guesses front if |g_az| <= 90 else inverted
                    fb_ok = 1.0 if abs(g_az) <= 90.0 else 0.0
                    az_err = min(err_direct, err_mirror)
                else:
                    fb_ok = 1.0 if (math.cos(math.radians(best_e["az"])) * math.cos(math.radians(g_az)) >= 0) else 0.0
                    az_err = err_direct
                if az_err <= 45.0 or best_e["cls"] == g_cls:
                    az_list.append(az_err)
                    cls_list.append(1.0 if best_e["cls"] == g_cls else 0.0)
                    fb_list.append(fb_ok)

        try:
            for fi in range(total_frames):
                t_rel = fi / FPS
                t_abs = seg_start + t_rel

                gt_evs = nearest_gt_for(t_abs, ue_frames)
                for g in gt_evs:
                    timeline_gt.append((t_rel, g.get("cls", "Other")))

                while rec_idx < len(records) and records[rec_idx]["t_seg"] <= t_rel:
                    rec = records[rec_idx]
                    disp_st.push(rec["ev_st"], rec["t_seg"])
                    disp_71.push(rec["ev_71"], rec["t_seg"])
                    st_lat_hist.append(rec["ms_st"])
                    s71_lat_hist.append(rec["ms_71"])
                    for e in rec["ev_st"]:
                        timeline_st.append((rec["t_seg"], e["cls"]))
                    for e in rec["ev_71"]:
                        timeline_71.append((rec["t_seg"], e["cls"]))
                    rec_gt = nearest_gt_for(rec["t_abs"], ue_frames)
                    eval_hop(rec["ev_st"], rec_gt, True, st_az_errs, st_cls_hits, st_fb_hits)
                    eval_hop(rec["ev_71"], rec_gt, False, s71_az_errs, s71_cls_hits, s71_fb_hits)
                    rec_idx += 1

                disp_st.prune(t_rel)
                disp_71.prune(t_rel)
                act_st = disp_st.active(t_rel)
                act_71 = disp_71.active(t_rel)

                img = Image.new("RGBA", (WIDTH, HEIGHT), BG_DARK + (255,))
                overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
                draw_bg = ImageDraw.Draw(img)
                draw_ov = ImageDraw.Draw(overlay)

                # Top Header with signature emerald accent strip
                draw_bg.rectangle([0, 0, WIDTH, 6], fill=ACCENT_GREEN + (255,))
                draw_bg.rectangle([0, 6, WIDTH, 88], fill=(15, 30, 52, 255))
                draw_bg.line([0, 88, WIDTH, 88], fill=CARD_BORDER, width=2)
                draw_bg.text((40, 16), "SoundCompass Live Inference: 2ch Stereo vs 7.1 Surround Hybrid",
                             font=f_title, fill=TEXT_MAIN)
                draw_bg.text((40, 54),
                             f"Real UE5.8 8ch WASAPI Loopback (collect_test @ t={seg_start:.0f}s+{t_rel:04.1f}s / {SEG_DUR_S:.0f}s · hop=50ms)",
                             font=f_sub, fill=TEXT_MUTED)

                # GT badge top-right (right-aligned)
                gt_txt = f"UE Ground Truth Active: {len(gt_evs)}"
                badge_w = 340
                draw_bg.rounded_rectangle([WIDTH - 40 - badge_w, 22, WIDTH - 40, 68],
                                          radius=10, fill=(22, 42, 70, 255),
                                          outline=(ACCENT_YELLOW if gt_evs else CARD_BORDER), width=2)
                tw = draw_bg.textbbox((0, 0), gt_txt, font=f_card)[2]
                draw_bg.text((WIDTH - 40 - badge_w + (badge_w - tw) / 2, 32), gt_txt,
                             font=f_card, fill=ACCENT_YELLOW if gt_evs else TEXT_MUTED)

                card_w, card_h = 900, 620
                left_box = (36, 108, 36 + card_w, 108 + card_h)
                right_box = (WIDTH - 36 - card_w, 108, WIDTH - 36, 108 + card_h)

                def draw_pill_label(draw_target, px: float, py: float, text: str, text_col, font_obj,
                                    placed_rects: list[tuple[float, float, float, float]], x_min: float, x_max: float):
                    bb = draw_target.textbbox((0, 0), text, font=font_obj)
                    lw = (bb[2] - bb[0]) + 14
                    lh = (bb[3] - bb[1]) + 8
                    lx = float(np.clip(px - lw * 0.5, x_min + 8, x_max - lw - 8))
                    ly = float(py)
                    for step in range(8):
                        conflict = False
                        for rx0, ry0, rx1, ry1 in placed_rects:
                            if not (lx + lw < rx0 or lx > rx1 or ly + lh < ry0 or ly > ry1):
                                conflict = True
                                break
                        if not conflict:
                            break
                        ly += 24 if (step % 2 == 0) else -48
                    placed_rects.append((lx, ly, lx + lw, ly + lh))
                    draw_ov.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=6,
                                              fill=(11, 25, 44, 215), outline=text_col[:3] + (190,), width=1)
                    return (lx + 7, ly + 3, text, font_obj, text_col)

                pending_texts: list[tuple[float, float, str, ImageFont.FreeTypeFont, tuple]] = []

                def draw_radar_panel(box, title, subtitle, accent, active_items, mirror_mode: bool):
                    x0, y0, x1, y1 = box
                    draw_bg.rounded_rectangle(box, radius=12, fill=CARD_BG, outline=CARD_BORDER, width=2)
                    draw_bg.rounded_rectangle([x0, y0, x1, y0 + 56], radius=12, fill=(21, 41, 70, 255))
                    draw_bg.rectangle([x0, y0 + 44, x1, y0 + 56], fill=(21, 41, 70, 255))
                    draw_bg.line([x0, y0 + 56, x1, y0 + 56], fill=CARD_BORDER, width=1)
                    draw_bg.text((x0 + 22, y0 + 14), title, font=f_card, fill=accent)
                    sub_w = draw_bg.textbbox((0, 0), subtitle, font=f_small)[2]
                    draw_bg.text((x1 - 22 - sub_w, y0 + 19), subtitle, font=f_small, fill=TEXT_MUTED)

                    cx = x0 + card_w // 2
                    cy = y0 + 56 + (card_h - 56) // 2 + 8
                    max_r = 224

                    # Soft translucent zone overlays via draw_ov (alpha composited later)
                    if mirror_mode:
                        draw_ov.chord([cx - max_r, cy - max_r, cx + max_r, cy + max_r],
                                      start=0, end=180, fill=(224, 90, 71, 32))
                        draw_ov.line([cx - max_r - 12, cy, cx + max_r + 12, cy], fill=(224, 90, 71, 130), width=2)
                        draw_bg.text((cx + max_r - 172, cy + 8), "Mirror Zone (Front=Back)", font=f_small, fill=(248, 113, 113))
                    else:
                        draw_ov.polygon([(cx, cy), (cx - 55, cy - 135), (cx + 55, cy - 135)],
                                        fill=(16, 185, 129, 28))
                    if mirror_mode:
                        draw_ov.polygon([(cx, cy), (cx - 55, cy - 135), (cx + 55, cy - 135)],
                                        fill=(56, 189, 248, 26))

                    # Concentric rings: 10m, 20m, 32m
                    for d_m, lbl in [(10, "10m"), (20, "20m"), (32, "32m")]:
                        frac = 0.20 + 0.72 * (d_m / 35.0)
                        rr = int(max_r * frac)
                        draw_bg.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(45, 72, 108), width=2)
                        draw_bg.text((cx + 6, cy - rr + 3), lbl, font=f_small, fill=(100, 128, 160))
                    draw_bg.line([cx, cy - max_r, cx, cy + max_r], fill=(34, 58, 90), width=1)
                    draw_bg.line([cx - max_r, cy, cx + max_r, cy], fill=(34, 58, 90), width=1)
                    draw_bg.text((cx - 28, cy - max_r - 22), "FRONT 0°", font=f_small, fill=TEXT_MUTED)
                    draw_bg.text((cx - 34, cy + max_r + 6), "REAR ±180°", font=f_small, fill=TEXT_MUTED)
                    draw_bg.text((cx - max_r - 44, cy - 8), "-90°", font=f_small, fill=TEXT_MUTED)
                    draw_bg.text((cx + max_r + 8, cy - 8), "+90°", font=f_small, fill=TEXT_MUTED)
                    draw_bg.ellipse([cx - 7, cy - 7, cx + 7, cy + 7], fill=TEXT_MAIN)

                    placed_rects: list[tuple[float, float, float, float]] = []

                    # UE Ground Truth markers (white hollow diamonds + spaced pill)
                    for idx_g, g in enumerate(gt_evs[:3]):
                        gaz = float(g.get("az", 0.0))
                        gdist = g.get("dist_m")
                        gcls = g.get("cls", "?")
                        gx, gy = az_dist_to_xy(cx, cy, max_r, gaz, gdist)
                        sz = 12
                        pts = [(gx, gy - sz), (gx + sz, gy), (gx, gy + sz), (gx - sz, gy)]
                        draw_ov.polygon(pts, outline=GT_COLOR + (235,), width=3)
                        pending_texts.append(
                            draw_pill_label(draw_bg, gx, gy - 36 - (idx_g % 2) * 20,
                                            f"GT:{gcls} ({gaz:+.0f}°)", GT_COLOR + (255,), f_small,
                                            placed_rects, x0, x1)
                        )

                    # AI Model markers (max 3 deduplicated)
                    for ev, alpha in active_items:
                        clr = CLS_COLORS.get(ev["cls"], ACCENT_BLUE)
                        mx, my = az_dist_to_xy(cx, cy, max_r, ev["az"], ev["dist_m"])
                        draw_ov.line([cx, cy, mx, my], fill=clr + (int(145 * alpha),), width=3)
                        r_dot = 21
                        draw_ov.ellipse([mx - r_dot, my - r_dot, mx + r_dot, my + r_dot],
                                        fill=(11, 25, 44, int(235 * alpha)),
                                        outline=clr + (int(255 * alpha),), width=3)
                        pending_texts.append(
                            draw_pill_label(draw_bg, mx, my + 24,
                                            f"{ev['cls']} {ev['conf']:.0%} ({ev['az']:+.0f}°)",
                                            clr + (int(255 * alpha),), f_tag, placed_rects, x0, x1)
                        )
                        if mirror_mode and ev["fb"] < 0.5:
                            m_az = wrap_deg(180.0 - ev["az"])
                            mmx, mmy = az_dist_to_xy(cx, cy, max_r, m_az, ev["dist_m"])
                            draw_ov.line([cx, cy, mmx, mmy], fill=(224, 90, 71, int(95 * alpha)), width=2)
                            draw_ov.ellipse([mmx - 14, mmy - 14, mmx + 14, mmy + 14],
                                            outline=(224, 90, 71, int(195 * alpha)), width=2)
                            pending_texts.append(
                                draw_pill_label(draw_bg, mmx, mmy + 18,
                                                f"Mirror? ({m_az:+.0f}°)",
                                                (248, 113, 113, int(225 * alpha)), f_small, placed_rects, x0, x1)
                            )

                draw_radar_panel(
                    left_box,
                    "2ch Stereo SELD",
                    "fb = 0.0  ·  Front/Back Mirror Ambiguity",
                    ACCENT_ORANGE,
                    act_st,
                    mirror_mode=True,
                )
                draw_radar_panel(
                    right_box,
                    "7.1 Surround Hybrid",
                    "fb = 1.0  ·  True 360° Vector + AI Ensemble",
                    ACCENT_GREEN,
                    act_71,
                    mirror_mode=False,
                )

                # Composite all translucent overlays smoothly, then draw crisp icons & label texts on top
                img = Image.alpha_composite(img, overlay)
                for box_ref, items in [(left_box, act_st), (right_box, act_71)]:
                    x0, y0, x1, y1 = box_ref
                    cx = x0 + card_w // 2
                    cy = y0 + 56 + (card_h - 56) // 2 + 8
                    for ev, alpha in items:
                        clr = CLS_COLORS.get(ev["cls"], ACCENT_BLUE)
                        mx, my = az_dist_to_xy(cx, cy, 224, ev["az"], ev["dist_m"])
                        ic = icons.get(ev["cls"], icons.get("Unknown"))
                        if ic is not None:
                            img.alpha_composite(tint_icon(ic, clr, alpha), (int(mx - 15), int(my - 15)))
                draw = ImageDraw.Draw(img)
                for tx, ty, ttxt, tfont, tcol in pending_texts:
                    draw.text((tx, ty), ttxt, font=tfont, fill=tcol)

                # Bottom Comparison KPIs + Timeline
                bot_box = (36, 744, WIDTH - 36, HEIGHT - 26)
                draw.rounded_rectangle(bot_box, radius=12, fill=CARD_BG, outline=CARD_BORDER, width=2)

                st_mae = f"{np.mean(st_az_errs):.1f}°" if st_az_errs else "--"
                s71_mae = f"{np.mean(s71_az_errs):.1f}°" if s71_az_errs else "--"
                st_dir = f"{100.0 * np.mean([e <= 30.0 for e in st_az_errs]):.1f}%" if st_az_errs else "--"
                s71_dir = f"{100.0 * np.mean([e <= 30.0 for e in s71_az_errs]):.1f}%" if s71_az_errs else "--"
                st_fb = f"{100.0 * np.mean(st_fb_hits):.1f}%" if st_fb_hits else "--"
                s71_fb = f"{100.0 * np.mean(s71_fb_hits):.1f}%" if s71_fb_hits else "--"
                st_ms = f"{np.mean(st_lat_hist):.1f} ms" if st_lat_hist else "--"
                s71_ms = f"{np.mean(s71_lat_hist):.1f} ms" if s71_lat_hist else "--"

                draw.text((64, 760), "Running Metrics on Segment", font=f_card, fill=TEXT_MAIN)
                kpis = [
                    ("2ch Stereo Front/Back", st_fb, ACCENT_RED),
                    ("7.1 Hybrid Front/Back", s71_fb, ACCENT_GREEN),
                    ("Azimuth MAE (2ch / 7.1)", f"{st_mae} / {s71_mae}", ACCENT_BLUE),
                    ("Dir Hit ≤30° (2ch / 7.1)", f"{st_dir} / {s71_dir}", ACCENT_YELLOW),
                    ("Hop Latency (2ch / 7.1)", f"{st_ms} / {s71_ms}", TEXT_MAIN),
                ]
                kx = 64
                for label, val, col in kpis:
                    draw.text((kx, 796), label, font=f_small, fill=TEXT_MUTED)
                    draw.text((kx, 818), val, font=f_kpi, fill=col)
                    kx += 365

                # Timeline tracks
                tl_x0, tl_x1 = 220, WIDTH - 64
                rows_tl = [
                    (895, "UE Ground Truth", timeline_gt, GT_COLOR),
                    (945, "2ch Stereo AI", timeline_st, ACCENT_ORANGE),
                    (995, "7.1 Surround AI", timeline_71, ACCENT_GREEN),
                ]
                draw.text((tl_x0, 868), "0s", font=f_small, fill=TEXT_MUTED)
                draw.text((tl_x1 - 30, 868), f"{SEG_DUR_S:.0f}s", font=f_small, fill=TEXT_MUTED)
                for ry, rlabel, ev_list, rcol in rows_tl:
                    draw.text((64, ry - 9), rlabel, font=f_tag, fill=rcol)
                    draw.line([tl_x0, ry, tl_x1, ry], fill=(40, 52, 75), width=4)
                    for et, ecls in ev_list:
                        px = int(tl_x0 + (et / SEG_DUR_S) * (tl_x1 - tl_x0))
                        ec = CLS_COLORS.get(ecls, rcol)
                        draw.line([px, ry - 11, px, ry + 11], fill=ec, width=3)
                # Playhead
                ph_x = int(tl_x0 + (t_rel / SEG_DUR_S) * (tl_x1 - tl_x0))
                draw.line([ph_x, 875, ph_x, 1020], fill=ACCENT_BLUE, width=2)

                rgb = img.convert("RGB")
                # Pick a rich poster frame with active rear UE GT and 7.1 predictions
                n_rear_gt = sum(1 for g in gt_evs if abs(float(g.get("az", 0.0))) > 105.0)
                poster_score = len(gt_evs) * 2 + len(act_71) * 3 + n_rear_gt * 5
                if 3.0 <= t_rel <= SEG_DUR_S - 2.0 and poster_score > best_poster_score:
                    best_poster_score = poster_score
                    poster_img = rgb.copy()

                if fi % 150 == 0:
                    print(f"  [render] frame {fi}/{total_frames}", flush=True)
                assert proc.stdin is not None
                proc.stdin.write(rgb.tobytes())

            proc.stdin.close()
            rc = proc.wait()
            log_fh.close()
            stderr_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace")
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed ({rc}): {stderr_txt}")
        finally:
            if proc.poll() is None:
                proc.kill()
            if not log_fh.closed:
                log_fh.close()

        if poster_img is None:
            poster_img = Image.new("RGB", (WIDTH, HEIGHT), BG_DARK)
        poster_img.save(str(OUT_POSTER), format="PNG")

        summary = {
            "seg_start_s": seg_start,
            "frames": total_frames,
            "st_az_mae": float(np.mean(st_az_errs)) if st_az_errs else None,
            "s71_az_mae": float(np.mean(s71_az_errs)) if s71_az_errs else None,
            "st_cls_acc": float(np.mean(st_cls_hits)) if st_cls_hits else None,
            "s71_cls_acc": float(np.mean(s71_cls_hits)) if s71_cls_hits else None,
            "st_dir_hit": float(np.mean([e <= 30.0 for e in st_az_errs])) if st_az_errs else None,
            "s71_dir_hit": float(np.mean([e <= 30.0 for e in s71_az_errs])) if s71_az_errs else None,
            "st_fb_acc": float(np.mean(st_fb_hits)) if st_fb_hits else None,
            "s71_fb_acc": float(np.mean(s71_fb_hits)) if s71_fb_hits else None,
            "st_ms_mean": float(np.mean([r["ms_st"] for r in records])) if records else None,
            "s71_ms_mean": float(np.mean([r["ms_71"] for r in records])) if records else None,
        }
        OUT_METRICS.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    info = sf.info(str(WAV_PATH))
    _, ue_frames = load_ue_frames()
    seg_start = find_best_segment(ue_frames, info.duration)
    read_start = max(0.0, seg_start - WARMUP_AUDIO_S - WINDOW_S)
    read_dur = WARMUP_AUDIO_S + WINDOW_S + SEG_DUR_S + 0.5
    s0 = int(round(read_start * info.samplerate))
    n_frames = int(round(read_dur * info.samplerate))
    audio8, sr = sf.read(str(WAV_PATH), start=s0, frames=n_frames, dtype="float32", always_2d=True)
    trace = run_inference_trace(audio8, sr, seg_start)
    render_video(seg_start, ue_frames, trace)


if __name__ == "__main__":
    main()
