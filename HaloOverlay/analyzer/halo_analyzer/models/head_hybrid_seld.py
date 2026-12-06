"""Built-in hybrid 2026 SELD + GPU Ensemble adapter (`head_hybrid_seld`).

Combines:
  - `frame_stereo_seld` (2.7 ms): 50 ms frame SED, Zero-Target SAD gate, and per-class (azimuth, dist_m)
  - `head_gpu_ensemble` (5.5 ms): fine-tuned EfficientAT mn10 + CLAP HTSAT classification accuracy

When `sad_max < sad_threshold` (including <-66 dBFS digital silence), `head_gpu_ensemble` is skipped
completely to save GPU compute on background-only hops. Works in single-pass joint mode with
`pipeline.py` (`--classifier head_hybrid_seld --spatial head_hybrid_seld`).
"""
from pathlib import Path

import numpy as np

from .frame_stereo_seld import Adapter as FrameSELDAdapter
from .head_gpu_ensemble import Adapter as GPUEnsembleAdapter


class Adapter:
    """Unified single-pass hybrid classifier + stereo spatial SELD adapter."""

    name = "head_hybrid_seld (GPU Ensemble + 2026 Frame Stereo SELD)"

    def __init__(
        self,
        device: str = "cuda",
        ckpt_path: Path | None = None,
        use_cuda_graph: bool = True,
        sad_threshold: float | None = None,
        w_ens: float | None = None,
        causal_frames: int = 0,
    ):
        self.seld = FrameSELDAdapter(
            device=device,
            ckpt_path=ckpt_path,
            use_cuda_graph=use_cuda_graph,
            sad_threshold=sad_threshold,
            causal_frames=causal_frames,
        )
        self.ens = GPUEnsembleAdapter(device=device, use_cuda_graph=use_cuda_graph)
        self.classes = list(self.seld.classes)
        self.sad_threshold = float(self.seld.sad_threshold)
        self.w_ens = float(w_ens if w_ens is not None else self.seld.hybrid_weight)
        self.recommended_thresholds = dict(self.seld.hybrid_thresholds)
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
                # Below SAD threshold / digital silence: skip ensemble & return attenuated SELD scores
                out.append(seld_outs[i])
                continue

            sc_s = seld_outs[i][0]["scores"]
            p_e = ens_map[i]
            fused = {
                c: self.w_ens * float(p_e[j]) + (1.0 - self.w_ens) * float(sc_s[c])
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
