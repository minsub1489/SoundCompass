"""Strongest Hybrid 2026 Stereo SELD (`head_strong_hybrid_seld`).

Combines:
  - `frame_stereo_seld` (~3 ms): 50 ms frame SED, Zero-Target SAD gate, and per-class (azimuth, dist_m)
  - `head_strong_ensemble` (~18 ms): EAT-large (LoRA+2blks) + EfficientAT mn40_as_ext

Skips the heavy backbone ensemble completely when `sad_max < sad_threshold` (or <-66 dBFS silence),
and runs in single-pass joint mode (`--classifier head_strong_hybrid_seld --spatial head_strong_hybrid_seld`).
"""
from pathlib import Path

import numpy as np

from .frame_stereo_seld import Adapter as FrameSELDV1Adapter
from .frame_stereo_seld_v2 import Adapter as FrameSELDV2Adapter, resolve_ckpt as resolve_v2_ckpt
from .head_strong_ensemble import Adapter as StrongEnsembleAdapter


class Adapter:
    """Unified single-pass strongest stereo classifier + 50 ms spatial SELD adapter."""

    name = "head_strong_hybrid_seld (EAT-large+mn40 + Frame Stereo SELD)"

    def __init__(
        self,
        device: str = "cuda",
        ckpt_path: Path | None = None,
        use_cuda_graph: bool = True,
        sad_threshold: float | None = None,
        w_strong: float | None = None,
        causal_frames: int = 0,
        seld_version: str = "auto",
    ):
        if seld_version not in ("auto", "v1", "v2"):
            raise ValueError(f"seld_version must be 'auto', 'v1', or 'v2', got {seld_version!r}")
        use_v2 = seld_version == "v2"
        if seld_version == "auto":
            # v1 (mn10_as) stays faster (2.84 vs 3.74 ms) and complements EAT+mn40 in StrongEnsemble
            # with better test2_bin (0.6427 vs 0.6385), collect_test (0.5654 vs 0.5497), and az_s (11.33 vs 15.75 deg).
            use_v2 = False
        seld_cls = FrameSELDV2Adapter if use_v2 else FrameSELDV1Adapter
        self.seld_version = "v2" if use_v2 else "v1"
        self.seld = seld_cls(
            device=device,
            ckpt_path=ckpt_path,
            use_cuda_graph=use_cuda_graph,
            sad_threshold=sad_threshold,
            causal_frames=causal_frames,
        )
        self.ens = StrongEnsembleAdapter(device=device, use_cuda_graph=use_cuda_graph)
        self.classes = list(self.seld.classes)
        self.sad_threshold = float(self.seld.sad_threshold)
        self.w_strong = float(w_strong if w_strong is not None else getattr(self.ens, "hybrid_weight", 0.80))
        hyb_map = getattr(self.ens, "hybrid_thresholds", self.ens.recommended_thresholds)
        self.recommended_thresholds = {
            c: float(np.clip(hyb_map.get(c, 0.4), 0.25, 0.55))
            for c in self.classes
        }
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)

    def set_causal_frames(self, n: int) -> None:
        self.seld.set_causal_frames(n)

    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []
        seld_outs, sp_maps, sad_maxs = self.seld.predict_detailed_batch(audios, sr)
        active_idx = [i for i in range(len(audios)) if float(sad_maxs[i]) >= self.sad_threshold]

        ens_map: dict[int, np.ndarray] = {}
        if active_idx:
            ens_probs = self.ens.predict_probs_batch([audios[i] for i in active_idx], sr)
            for row_i, orig_i in enumerate(active_idx):
                ens_map[orig_i] = ens_probs[row_i]

        out: list[list[dict]] = []
        for i in range(len(audios)):
            if i not in ens_map:
                out.append(seld_outs[i])
                continue
            sc_s = seld_outs[i][0]["scores"]
            p_e = ens_map[i]
            fused = {
                c: self.w_strong * float(p_e[j]) + (1.0 - self.w_strong) * float(sc_s[c])
                for j, c in enumerate(self.classes)
            }
            order = sorted(range(len(self.classes)), key=lambda j: -fused[self.classes[j]])
            picks = [order[0]] + [j for j in order[1:3] if fused[self.classes[j]] >= self.thresholds[j]]

            sp_map = sp_maps[i]
            fb_az = seld_outs[i][0].get("azimuth")
            fb_d = seld_outs[i][0].get("distance")
            items: list[dict] = []
            for j in picks:
                c = self.classes[j]
                az, dm = sp_map.get(c, (fb_az, fb_d))
                items.append({
                    "class": c,
                    "scores": fused,
                    "azimuth": az,
                    "distance": dm,
                    "sad": float(sad_maxs[i]),
                })
            out.append(items)
        return out

    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
