"""2-Hour (7,200 s/epoch) GPU-Accelerated Online Synthesizer & M1 Backbone Probe.

STRICT ZERO LEAKAGE:
  - Draws target stems ONLY from HaloOverlay/training/train_sfx/manifest.csv (`split == "train"` for train,
    `split == "val"` for val) and background beds from `train_sfx/esc50_bg` (deterministic 80/20 split).
  - Never loads `split == "test"`, `SoundTestSetup`, `data_test2_*`, `collect_test`, `collect_map`, or `data71`.

Supports:
  - layout="stereo": ITD + ILD head-shadow + reverb + occlusion, returning `(B, 2, 32000)`, T=20 strong
    frame SED/SAD/ACCDOA targets, AND `(B, 3, 32000)` clean mono stems + per-stem labels for JSS (#4B).
  - layout="7.1": full 360-deg `LAYOUT_71` pairwise `pan_71` + `spread_71` background + L<->R mirror aug,
    returning `(B, 8, 32000)` and 360-deg T=20 targets for native 7.1 SELD (#3).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))

from adapters._common import CLASSES  # noqa: E402
from halo_analyzer.surround import LAYOUT_71  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

SR = 32000
TARGET_SAMPLES = SR
N_FRAMES = 20
N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Sorted directional 7.1 speakers: [(angle_deg, ch_idx), ...] excluding LFE (ch 3)
SPEAKERS_71 = sorted((float(ang), int(ch)) for ch, ang in LAYOUT_71.items() if ang is not None)
# Pairwise L<->R swap permutation for 7.1 augmentation: 0<->1, 2->2, 3->3, 4<->5, 6<->7
MIRROR_71 = [1, 0, 2, 3, 5, 4, 7, 6]


def assert_leak_free_manifest(split: str) -> None:
    df = pd.read_csv(ME / "train_sfx" / "manifest.csv")
    sub = df[df["split"] == split]
    assert len(sub) > 0, f"empty manifest split={split}"
    forbidden = ("soundtestsetup", "data71", "data_test", "collect_test", "collect_map")
    for p in sub["file"].astype(str):
        low = p.lower()
        assert not any(tok in low for tok in forbidden), f"leakage detected in path: {p}"


class OnlineSynth2H:
    """Deterministic 7,200 s/epoch (train) or 1,200 s (val) online acoustic scene synthesizer."""

    def __init__(self, split: str = "train", layout: str = "stereo", device: str = DEVICE, seed: int = 2026):
        assert split in ("train", "val"), f"invalid split={split}; test split forbidden"
        assert layout in ("stereo", "7.1"), f"invalid layout={layout}"
        assert_leak_free_manifest(split)

        self.split = split
        self.layout = layout
        self.device = torch.device(device)
        self.base_seed = int(seed)
        self.n_scenes = 7200 if split == "train" else 1200

        tr_w, tr_l, tr_c, va_w, va_l, va_c, bg_w, bg_l = load_stem_pools()
        bg_mask = ((np.arange(len(bg_w)) % 5) != 0) if split == "train" else ((np.arange(len(bg_w)) % 5) == 0)

        w = tr_w if split == "train" else va_w
        l = tr_l if split == "train" else va_l
        c = tr_c if split == "train" else va_c

        self.wavs_gpu = torch.from_numpy(w).to(self.device)
        self.lens = l.astype(np.int32)
        self.cls_ids = np.array([CLS_TO_IDX[str(x)] for x in c], dtype=np.int32)
        self.by_cls = {ci: np.where(self.cls_ids == ci)[0] for ci in range(N_CLASSES)}

        self.bg_gpu = torch.from_numpy(bg_w[bg_mask]).to(self.device)
        self.bg_lens = bg_l[bg_mask].astype(np.int32)

        self.idx_32k = torch.arange(TARGET_SAMPLES, device=self.device, dtype=torch.float32)
        self.frame_s = np.arange(N_FRAMES, dtype=np.float32) * 0.05
        self.frame_e = self.frame_s + 0.05

        # Precompute 32 synthetic room impulse responses (RT60 ~ 0.15..0.55 s, 4096 taps) on GPU
        ir_rng = np.random.default_rng(1337)
        irs = np.zeros((32, 4096), dtype=np.float32)
        t_ir = np.arange(4096, dtype=np.float32) / SR
        for k in range(32):
            rt60 = float(ir_rng.uniform(0.15, 0.55))
            decay = np.exp(-6.9078 * t_ir / rt60)
            noise = ir_rng.normal(0.0, 1.0, 4096).astype(np.float32) * decay
            noise[0] = 1.0
            # Add 4 discrete early reflections in 8..60 ms
            for _ in range(4):
                tap = int(ir_rng.integers(int(0.008 * SR), int(0.06 * SR)))
                noise[tap] += float(ir_rng.uniform(0.15, 0.45)) * float(ir_rng.choice([-1.0, 1.0]))
            noise /= float(np.sqrt(np.sum(noise ** 2)) + 1e-8)
            irs[k] = noise
        self.rir_fft = torch.fft.rfft(torch.from_numpy(irs).to(self.device), n=TARGET_SAMPLES + 4096)

        # Precompute 4 occlusion/air-absorption FIR LPF kernels (cutoff 900..3600 Hz)
        lpfs = []
        for fc in (900.0, 1600.0, 2600.0, 4200.0):
            ntaps = 33
            n = np.arange(ntaps, dtype=np.float32) - (ntaps - 1) / 2.0
            h = np.sinc(2.0 * fc / SR * n) * np.hanning(ntaps)
            h /= np.sum(h)
            lpfs.append(h.astype(np.float32))
        self.lpf_kernels = torch.from_numpy(np.stack(lpfs)).unsqueeze(1).to(self.device)  # (4, 1, 33)

    def _apply_lpf(self, mono: torch.Tensor, k_idx: int) -> torch.Tensor:
        return F.conv1d(mono.view(1, 1, -1), self.lpf_kernels[k_idx:k_idx + 1], padding=16).view(-1)

    def _apply_rir(self, mono: torch.Tensor, ir_idx: int, wet: float) -> torch.Tensor:
        dry = mono * (1.0 - 0.35 * wet)
        rev = torch.fft.irfft(torch.fft.rfft(mono, n=TARGET_SAMPLES + 4096) * self.rir_fft[ir_idx], n=TARGET_SAMPLES + 4096)[:TARGET_SAMPLES]
        return dry + wet * rev

    def _place_stereo(self, mono: torch.Tensor, az_deg: float, gain: float) -> torch.Tensor:
        th = math.radians(az_deg + 90.0) * 0.5
        rad = math.radians(az_deg)
        tau = 0.0875 / 343.0 * (rad + math.sin(rad))
        d = tau * SR

        def shift(sig: torch.Tensor, ds: float) -> torch.Tensor:
            if ds <= 1e-4:
                return sig
            pos = (self.idx_32k - ds).clamp(0.0, TARGET_SAMPLES - 1.0001)
            i0 = pos.long()
            fr = pos - i0.float()
            return sig[i0] * (1.0 - fr) + sig[(i0 + 1).clamp(max=TARGET_SAMPLES - 1)] * fr

        l_sig = shift(mono, max(0.0, d)) * math.cos(th)
        r_sig = shift(mono, max(0.0, -d)) * math.sin(th)
        # Subtle contralateral head-shadowing attenuation on large angles
        if abs(az_deg) > 35.0:
            shadow = self._apply_lpf(mono, 2)
            mix = min(0.45, (abs(az_deg) - 35.0) / 120.0)
            if az_deg > 0:
                l_sig = (1.0 - mix) * l_sig + mix * shift(shadow, max(0.0, d)) * math.cos(th)
            else:
                r_sig = (1.0 - mix) * r_sig + mix * shift(shadow, max(0.0, -d)) * math.sin(th)
        return torch.stack([l_sig, r_sig], dim=0) * gain

    def _place_71(self, mono: torch.Tensor, az_deg: float, gain: float) -> torch.Tensor:
        out = torch.zeros((8, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
        for k, (a0, c0) in enumerate(SPEAKERS_71):
            a1, c1 = SPEAKERS_71[(k + 1) % len(SPEAKERS_71)]
            span = (a1 - a0) % 360.0 or 360.0
            off = (az_deg - a0) % 360.0
            if off <= span:
                t = off / span * (math.pi * 0.5)
                out[c0] = mono * (gain * math.cos(t))
                out[c1] = mono * (gain * math.sin(t))
                return out
        return out

    def _spread_71(self, st_l: torch.Tensor, st_r: torch.Tensor, gain: float) -> torch.Tensor:
        out = torch.zeros((8, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
        s = gain / math.sqrt(3.0)
        for c in (0, 4, 6):
            out[c] = st_l * s
        for c in (1, 5, 7):
            out[c] = st_r * s
        return out

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        return_stems: bool = False,
        include_zt: bool = True,
    ) -> dict[str, torch.Tensor]:
        n_ch = 8 if self.layout == "7.1" else 2
        xb = torch.zeros((batch_size, n_ch, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
        sed_t = torch.zeros((batch_size, N_FRAMES, N_CLASSES), dtype=torch.float32, device=self.device)
        sad_t = torch.zeros((batch_size, N_FRAMES, 1), dtype=torch.float32, device=self.device)
        sp_t = torch.zeros((batch_size, N_FRAMES, N_CLASSES, 3), dtype=torch.float32, device=self.device)
        sp_m = torch.zeros((batch_size, N_FRAMES, N_CLASSES), dtype=torch.float32, device=self.device)
        stems = torch.zeros((batch_size, 3, TARGET_SAMPLES), dtype=torch.float32, device=self.device) if return_stems else None
        stem_cls = torch.zeros((batch_size, 3, N_CLASSES), dtype=torch.float32, device=self.device) if return_stems else None
        stem_act = torch.zeros((batch_size, 3), dtype=torch.float32, device=self.device) if return_stems else None
        stem_az = torch.zeros((batch_size, 3), dtype=torch.float32, device=self.device) if return_stems else None

        n_sfx = len(self.wavs_gpu)
        n_bg = len(self.bg_gpu)

        for b in range(batch_size):
            r = float(rng.random())
            # 30% 1-src, 35% 2-src (incl ~10% same-class), 20% 3-src, 15% Zero-Target (when include_zt)
            if include_zt:
                m_src = 1 if r < 0.30 else (2 if r < 0.65 else (3 if r < 0.85 else 0))
            else:
                m_src = 1 if r < 0.35 else (2 if r < 0.77 else 3)

            if m_src == 0:
                if rng.random() < 0.88 and n_bg > 0:
                    bi = int(rng.integers(0, n_bg))
                    bl = int(self.bg_lens[bi])
                    bw = self.bg_gpu[bi, :min(bl, TARGET_SAMPLES)].float()
                    if len(bw) < TARGET_SAMPLES:
                        bw = F.pad(bw, (0, TARGET_SAMPLES - len(bw)))
                    gain = float(10.0 ** (rng.uniform(-20.0, 0.0) / 20.0))
                    az_b = float(rng.uniform(-180.0, 180.0) if self.layout == "7.1" else rng.uniform(-90.0, 90.0))
                    if self.layout == "7.1":
                        st_b = self._place_stereo(bw, float(rng.uniform(-90.0, 90.0)), gain)
                        xb[b] = self._spread_71(st_b[0], st_b[1], 1.0)
                    else:
                        xb[b] = self._place_stereo(bw, az_b, gain)
                else:
                    xb[b] = torch.randn((n_ch, TARGET_SAMPLES), device=self.device) * float(10.0 ** (rng.uniform(-80.0, -48.0) / 20.0))
                continue

            # Pick m_src stems; ~10% of 2-src scenes intentionally share the same class!
            same_cls = (m_src == 2) and (rng.random() < (0.10 / 0.35))
            if same_cls:
                c0 = int(rng.integers(0, N_CLASSES))
                pool = self.by_cls[c0]
                if len(pool) >= 2:
                    picks = rng.choice(pool, size=2, replace=False)
                else:
                    picks = rng.choice(n_sfx, size=2, replace=False)
            else:
                picks = rng.choice(n_sfx, size=m_src, replace=False)
                while m_src > 1 and len({int(self.cls_ids[p]) for p in picks}) < m_src:
                    picks = rng.choice(n_sfx, size=m_src, replace=False)

            mix = torch.zeros((n_ch, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
            used_az = []
            for k_i, pi in enumerate(picks):
                vl = int(self.lens[pi])
                w = self.wavs_gpu[pi, :vl].float()
                dur_s = min(1.0, vl / float(SR))
                if vl >= TARGET_SAMPLES:
                    s0 = int(rng.integers(0, vl - TARGET_SAMPLES + 1))
                    seg = w[s0:s0 + TARGET_SAMPLES]
                    on_s = float(rng.uniform(0.0, 0.40)) if rng.random() < 0.35 else 0.0
                    if on_s > 0.0:
                        on_n = int(round(on_s * SR))
                        seg = torch.cat([torch.zeros(on_n, device=self.device), seg[:TARGET_SAMPLES - on_n]])
                    off_s = 1.0
                else:
                    on_s = float(rng.uniform(0.0, max(0.01, 0.88 - dur_s)))
                    on_n = int(round(on_s * SR))
                    seg = F.pad(w, (on_n, max(0, TARGET_SAMPLES - on_n - vl)))[:TARGET_SAMPLES]
                    off_s = min(1.0, on_s + dur_s)

                dist_m = float(rng.uniform(1.0, 34.0))
                gain = (4.0 / max(dist_m, 1.5)) * float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))

                # Occlusion (~20%) + distance HF rolloff (>14 m) + room reverb (~50%)
                if rng.random() < 0.20:
                    seg = self._apply_lpf(seg, int(rng.integers(0, 2)))
                    gain *= 0.7
                elif dist_m > 14.0:
                    seg = self._apply_lpf(seg, 3)

                if rng.random() < 0.50:
                    seg = self._apply_rir(seg, int(rng.integers(0, 32)), float(rng.uniform(0.20, 0.55)))

                if self.layout == "7.1":
                    az_deg = float(rng.uniform(-180.0, 180.0))
                    # Keep multi-sources separated when not same-class overlap
                    for _ in range(5):
                        if all(abs(((az_deg - prev + 180.0) % 360.0) - 180.0) >= 25.0 for prev in used_az):
                            break
                        az_deg = float(rng.uniform(-180.0, 180.0))
                    placed = self._place_71(seg, az_deg, gain)
                else:
                    az_deg = float(rng.uniform(-90.0, 90.0))
                    for _ in range(5):
                        if all(abs(az_deg - prev) >= 18.0 for prev in used_az):
                            break
                        az_deg = float(rng.uniform(-90.0, 90.0))
                    placed = self._place_stereo(seg, az_deg, gain)
                used_az.append(az_deg)
                mix = mix + placed

                cls_i = int(self.cls_ids[pi])
                active_f = (self.frame_e > on_s) & (self.frame_s < max(on_s + 0.10, off_s))
                rad = math.radians(az_deg)
                sed_t[b, active_f, cls_i] = 1.0
                sad_t[b, active_f, 0] = 1.0
                sp_t[b, active_f, cls_i, 0] = math.cos(rad)
                sp_t[b, active_f, cls_i, 1] = math.sin(rad)
                sp_t[b, active_f, cls_i, 2] = dist_m
                sp_m[b, active_f, cls_i] = 1.0

                if return_stems:
                    # Clean mono stem scaled by gain (pre-reverb/lpf or exact mono contribution to 0.5*(L+R))
                    mono_ref = 0.5 * (placed[0] + placed[1]) if self.layout == "stereo" else seg * gain
                    stems[b, k_i] = stems[b, k_i] + mono_ref
                    stem_cls[b, k_i, cls_i] = 1.0
                    stem_act[b, k_i] = 1.0
                    stem_az[b, k_i] = az_deg

            # Optional esc50_bg bed (60% of target scenes, SNR -10..+20 dB)
            if rng.random() < 0.60 and n_bg > 0:
                bi = int(rng.integers(0, n_bg))
                bl = int(self.bg_lens[bi])
                bw = self.bg_gpu[bi, :min(bl, TARGET_SAMPLES)].float()
                if len(bw) < TARGET_SAMPLES:
                    bw = F.pad(bw, (0, TARGET_SAMPLES - len(bw)))
                m_rms = mix.pow(2).mean().sqrt().clamp(min=1e-5)
                b_rms = bw.pow(2).mean().sqrt().clamp(min=1e-5)
                snr = float(rng.uniform(-10.0, 20.0))
                scale = float(m_rms / (b_rms * (10.0 ** (snr / 20.0))))
                if self.layout == "7.1":
                    # Stereo spread_71 bed (subtle L/R decorrelation via 4 ms offset)
                    bw_r = torch.roll(bw, shifts=128, dims=0)
                    mix = mix + self._spread_71(bw, bw_r, scale)
                else:
                    mix = mix + self._place_stereo(bw, float(rng.uniform(-90.0, 90.0)), scale)

            # Master gain +/- 6 dB
            mg = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0))
            xb[b] = mix * mg
            if return_stems:
                stems[b] = stems[b] * mg

        # Channel mirror augmentation (50%): L<->R swap & negate sin(az)
        flip = torch.from_numpy((rng.random(batch_size) < 0.5).astype(bool)).to(self.device)
        if flip.any():
            if self.layout == "7.1":
                xb[flip] = xb[flip][:, MIRROR_71]
            else:
                xb[flip] = xb[flip][:, [1, 0]]
            sp_t[flip, :, :, 1] = -sp_t[flip, :, :, 1]
            if return_stems:
                stem_az[flip] = -stem_az[flip]

        out = {
            "x": xb,
            "sed": sed_t,
            "sad": sad_t,
            "sp_t": sp_t,
            "sp_m": sp_m,
        }
        if return_stems:
            out["stems"] = stems
            out["stem_cls"] = stem_cls
            out["stem_act"] = stem_act
            out["stem_az"] = stem_az
        return out


def run_probe():
    print(f"=== M1 OnlineSynth2H + Backbone Probe (device={DEVICE}) ===", flush=True)
    rng = np.random.default_rng(7)
    for layout, ret_stems in (("stereo", True), ("7.1", False)):
        syn = OnlineSynth2H(split="train", layout=layout, device=DEVICE)
        t0 = time.perf_counter()
        n_batches = 25
        bs = 32
        for _ in range(n_batches):
            b = syn.sample_batch(bs, rng, return_stems=ret_stems)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        rate = (n_batches * bs) / dt
        print(
            f"  layout={layout}: shape={tuple(b['x'].shape)}, sed={tuple(b['sed'].shape)}, "
            f"sp={tuple(b['sp_t'].shape)}, speed={rate:.1f} scenes/s ({7200/rate:.1f}s for 2h epoch!)",
            flush=True,
        )
        if ret_stems:
            # Note: without bg noise stems sum == mono; check finite & non-NaN
            assert torch.isfinite(b["stems"]).all() and torch.isfinite(b["x"]).all()
        del syn
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    run_probe()
