"""7.1/5.1 Physics + AI Hybrid surround adapter (`head_surround71_hybrid`).

Combines:
  - Physics 360-deg localization + separation: `surround_peaks` + `separate_surround_tf` / `steer`
  - Strong AI classification: `head_strong_ensemble` (batched across peaks; falls back to `head_efficientat_mn10_game` if local HaloOverlay/training/weights are absent)
  - Optional `frame_surround71_seld` (`frame_surround71_seld_ue.pt` preferred when available): Zero-Target SAD gating and per-class metric distance (m)
"""
from pathlib import Path
import warnings

import numpy as np

from ..separation import separate_surround_tf
from ..surround import layout_for, steer, surround_peaks

REPO_ROOT = Path(__file__).resolve().parents[4]
UE_SELD_CKPT = REPO_ROOT / "HaloOverlay" / "training" / "weights" / "frame_surround71_seld_ue.pt"


class Adapter:
    """Unified single-pass 360-deg Physics Peaks + Strong Ensemble + 7.1 SELD adapter."""

    name = "head_surround71_hybrid (7.1 Physics Peaks + Strong Ensemble + 7.1 SELD)"
    supports_surround = True
    fb_certainty = 1.0

    def __init__(
        self,
        device: str = "cuda",
        use_cuda_graph: bool = True,
        sad_threshold: float | None = None,
        w_ens: float = 0.80,
        use_ue_seld: bool = True,
        seld_ckpt_path: Path | None = None,
        causal_frames: int = 0,
    ):
        self.device_str = device
        self.w_ens = float(w_ens)

        try:
            from .head_strong_ensemble import Adapter as StrongEnsembleAdapter

            self.ens = StrongEnsembleAdapter(device=device, use_cuda_graph=use_cuda_graph)
            self._strong_ens = True
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            warnings.warn(f"head_surround71_hybrid: strong ensemble unavailable ({exc}); falling back to mn10_game")
            from .head_efficientat_mn10_game import Adapter as Mn10Adapter

            self.ens = Mn10Adapter(device=device, use_cuda_graph=use_cuda_graph)
            self._strong_ens = False

        self.seld = None
        try:
            from .frame_surround71_seld import Adapter as SurroundSELDAdapter

            resolved = seld_ckpt_path
            if resolved is None and use_ue_seld and UE_SELD_CKPT.is_file():
                resolved = UE_SELD_CKPT
            self.seld = SurroundSELDAdapter(
                device=device,
                ckpt_path=resolved,
                use_cuda_graph=use_cuda_graph,
                sad_threshold=sad_threshold,
                causal_frames=causal_frames,
            )
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            warnings.warn(f"head_surround71_hybrid: 7.1 SELD unavailable ({exc}); running without SAD gate / metric distance")

        self.classes = list(self.ens.classes)
        self.sad_threshold = float(
            sad_threshold if sad_threshold is not None else (self.seld.sad_threshold if self.seld is not None else 0.25)
        )
        raw_th = getattr(self.ens, "hybrid_thresholds", getattr(self.ens, "recommended_thresholds", {}))
        self.recommended_thresholds = {
            c: float(np.clip(raw_th.get(c, 0.4), 0.25, 0.55))
            for c in self.classes
        }
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)

    def set_causal_frames(self, n: int) -> None:
        if self.seld is not None:
            self.seld.set_causal_frames(n)

    def _predict_ens_probs(self, clips: list[np.ndarray], sr: int) -> np.ndarray:
        if not clips:
            return np.zeros((0, len(self.classes)), dtype=np.float32)
        if self._strong_ens:
            return self.ens.predict_probs_batch(clips, sr)
        outs = self.ens.predict_batch(clips, sr)
        rows = []
        for items in outs:
            sc = items[0]["scores"] if items else {}
            rows.append([float(sc.get(c, 0.0)) for c in self.classes])
        return np.asarray(rows, dtype=np.float32)

    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []

        if self.seld is not None:
            seld_outs, sp_maps, sad_maxs = self.seld.predict_detailed_batch(audios, sr)
        else:
            seld_outs = [[] for _ in audios]
            sp_maps = [{} for _ in audios]
            sad_maxs = [1.0 for _ in audios]

        active_plans: dict[int, tuple[list[np.ndarray], list[float | None]]] = {}
        flat_clips: list[np.ndarray] = []
        slices: dict[int, tuple[int, int]] = {}

        for i, audio in enumerate(audios):
            if self.seld is not None and float(sad_maxs[i]) < self.sad_threshold:
                continue
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 2 and layout_for(arr.shape[1]) is not None:
                recent = arr[-min(len(arr), max(1, int(round(0.25 * sr)))):]
                peaks = surround_peaks(recent, sr, n_bands=24, max_peaks=3, nms_deg=15.0)
                if not peaks and len(arr) > len(recent):
                    peaks = surround_peaks(arr, sr, n_bands=24, max_peaks=3, nms_deg=15.0)
                if peaks:
                    azs: list[float | None] = [float(az) for az, _ in peaks]
                    clips = separate_surround_tf(arr, sr, [float(a) for a in azs]) if len(azs) > 1 else [steer(arr, float(azs[0]))]
                else:
                    dir_chs = [c for c, a in layout_for(arr.shape[1]).items() if a is not None]
                    omni = arr[:, dir_chs].mean(axis=1, keepdims=True)
                    fb_az = seld_outs[i][0].get("azimuth") if seld_outs[i] else None
                    azs = [None if fb_az is None else float(fb_az)]
                    clips = [omni]
            else:
                mono = arr[:, None] if arr.ndim == 1 else arr.mean(axis=1, keepdims=True)
                azs = [None]
                clips = [mono]

            start = len(flat_clips)
            flat_clips.extend(clips)
            slices[i] = (start, start + len(clips))
            active_plans[i] = (clips, azs)

        flat_probs = self._predict_ens_probs(flat_clips, sr) if flat_clips else np.zeros((0, len(self.classes)), dtype=np.float32)

        out: list[list[dict]] = []
        for i in range(len(audios)):
            if i not in active_plans:
                out.append(seld_outs[i])
                continue
            start, end = slices[i]
            probs = flat_probs[start:end]  # (P, C)
            azs = active_plans[i][1]
            seld_sc = seld_outs[i][0]["scores"] if (self.seld is not None and seld_outs[i]) else {}

            fused: dict[str, float] = {}
            peak_az_map: dict[str, float | None] = {}
            for j, c in enumerate(self.classes):
                best_p = int(np.argmax(probs[:, j]))
                ens_c = float(probs[best_p, j])
                peak_az_map[c] = azs[best_p]
                if self.seld is not None:
                    fused[c] = self.w_ens * ens_c + (1.0 - self.w_ens) * float(seld_sc.get(c, 0.0))
                else:
                    fused[c] = ens_c

            order = sorted(range(len(self.classes)), key=lambda j: -fused[self.classes[j]])
            picks = [order[0]] + [j for j in order[1:3] if fused[self.classes[j]] >= self.thresholds[j]]

            sp_i = sp_maps[i]
            fb_az = seld_outs[i][0].get("azimuth") if seld_outs[i] else None
            fb_dm = seld_outs[i][0].get("distance") if seld_outs[i] else None
            items: list[dict] = []
            for j in picks:
                c = self.classes[j]
                seld_az, seld_dm = sp_i.get(c, (fb_az, fb_dm))
                az = peak_az_map[c] if peak_az_map[c] is not None else seld_az
                items.append({
                    "class": c,
                    "scores": fused,
                    "azimuth": az,
                    "distance": seld_dm if self.seld is not None else None,
                    "sad": float(sad_maxs[i]) if self.seld is not None else None,
                })
            out.append(items)
        return out

    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
