"""DCASE 2025 Task 3 stereo SELD baseline (audio-only, multi-ACCDOA): stereo 24 kHz log-mel ->
13 STARSS classes x 3 tracks x (x, y, distance m) per 100 ms frame. https://github.com/partha2409/DCASE2025_seld_baseline

Features re-implemented in torch so they run on the chosen device; they match the repo's librosa pipeline
(stft n_fft 1024, hop 480, win 960, 64 mel, power_to_db top_db 80). Azimuth is front-folded by design
(-90..90). Only STARSS classes with a game counterpart get a class; the rest return class None.
"""
import pickle

import librosa
import numpy as np
import torch

from adapters._common import REPOS, in_repo, stereo_tensor

CKPT = REPOS / "DCASE2025_seld_baseline/checkpoints/SELDnet_audio_multiACCDOA_20250331_152343"
STARSS_TO_OURS = {0: "Voice", 1: "Voice", 3: "Alarm", 4: "Voice", 6: "Footstep", 7: "Door", 11: "Alarm", 12: "Impact"}  # 12 = knock
AZ_SIGN = -1.0  # DCASE azimuth is counter-clockwise (+ = left); ours is + = right. Checked on dry scenes.
NC, TRACKS = 13, 3


class Adapter:
    name = "DCASE2025 stereo SELD baseline"

    def __init__(self, device="cuda"):
        with in_repo(REPOS / "DCASE2025_seld_baseline"):
            from model import SELDModel

            params = pickle.load(open(CKPT / "config.pkl", "rb"))
            self.model = SELDModel(params)
        self.model.load_state_dict(torch.load(CKPT / "best_model.pth", map_location="cpu", weights_only=False)["seld_model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.window = torch.hann_window(960, periodic=True, device=self.device)
        self.melW = torch.tensor(librosa.filters.mel(sr=24000, n_fft=1024, n_mels=64), device=self.device)

    def features(self, x):
        spec = torch.stft(x, n_fft=1024, hop_length=480, win_length=960, window=self.window, center=True,
                          pad_mode="constant", return_complex=True).abs() ** 2  # (2, F, T)
        mel = torch.matmul(self.melW, spec)
        db = 10 * torch.log10(torch.clamp(mel, min=1e-10))
        db = torch.maximum(db, db.max() - 80.0)
        return db.transpose(1, 2)[None]  # (1, 2, T, 64)

    @torch.no_grad()
    def predict(self, audio, sr):
        out = self.model(self.features(stereo_tensor(audio, sr, 24000, self.device)))[0]  # (frames, 117)
        out = out.reshape(out.shape[0], TRACKS, 3, NC).cpu().numpy()  # [frame, track, (x, y, dist), class]
        act = np.hypot(out[:, :, 0], out[:, :, 1])  # (frames, tracks, classes)
        mean_act = act.mean(axis=0)
        picks = [tuple(i) for i in np.argwhere(mean_act > 0.5)]
        if not picks:  # always answer with the strongest track so the direction is scored
            picks = [np.unravel_index(int(np.argmax(mean_act)), mean_act.shape)]
        picks = sorted(picks, key=lambda tc: -mean_act[tc])[:3]
        preds = []
        for t, c in picks:
            w = act[:, t, c]
            x, y = (out[:, t, 0, c] * w).sum(), (out[:, t, 1, c] * w).sum()
            d = float(max(0.0, (out[:, t, 2, c] * w).sum() / max(w.sum(), 1e-9)))
            preds.append({"class": STARSS_TO_OURS.get(int(c)), "azimuth": AZ_SIGN * float(np.degrees(np.arctan2(y, x))),
                          "distance": d})
        return preds
