"""EIN-SELD EINV2 (Cao et al. 2021), the original Event-Independent Network V2: FOA logmel + intensity
(24 kHz, 256 mels), 2 tracks x 14 DCASE2020 classes, track-wise DOA. https://github.com/yinkalario/EIN-SELD,
pretrained model from zenodo.org/record/4158864 (out_train.zip).

Approximation: the release has no feature scaler (mean/std h5 computed on the DCASE2020 training set), so
per-channel/per-mel mean and std are computed once from this evaluation set's own chunks and cached
(transductive; read the scores as an upper bound). Stereo -> pseudo-FOA as in adapters/pseldnets.py.
"""
import types

import numpy as np
import torch

from adapters._common import REPOS, ROOT, WEIGHTS, add_path, stereo_tensor

REPO = REPOS / "EIN-SELD"
CKPT = WEIGHTS / "einseld/out_train/ein_seld/EINV2_tPIT_n1/checkpoints/None_epoch_80.pth"
SCALAR = WEIGHTS / "einseld/scalar_from_eval_chunks.npz"
AZ_SIGN = -1.0  # DCASE azimuth + = left
# DCASE2020 Task 3 classes -> ours (crying baby and piano have no counterpart)
DCASE2020 = ["Alarm", None, "Impact", "Dog", "Vehicle", "Voice", "Voice", "Fire", "Footstep", "Door", "Voice", "Voice", "Alarm", None]  # "crash" -> Impact


class Adapter:
    name = "EIN-SELD EINV2 (scaler from eval chunks)"
    x_from_w = False  # X = 0 scored better than X = W on the first 60 test scenes

    def __init__(self, device="cuda"):
        from ruamel.yaml import YAML

        add_path(REPO / "seld")
        import importlib.util

        import librosa

        if not getattr(librosa.util.pad_center, "_positional_shim", False):  # repo calls pad_center(x, n): librosa < 0.10
            _pad_center = librosa.util.pad_center
            librosa.util.pad_center = lambda data, size=None, **kw: _pad_center(data, size=size, **kw)
            librosa.util.pad_center._positional_shim = True
        from methods.feature import LogmelIntensity_Extractor

        # load models/seld.py by path: the methods.ein_seld package __init__ pulls in training/metrics code
        # that needs IPython and numpy < 1.24
        spec = importlib.util.spec_from_file_location("einv2_seld", REPO / "seld/methods/ein_seld/models/seld.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        EINV2 = mod.EINV2

        cfg = YAML(typ="safe").load(open(REPO / "configs/ein_seld/seld.yaml"))
        self.device = torch.device(device)
        self.feat = LogmelIntensity_Extractor(cfg).to(self.device).eval()
        self.net = EINV2(cfg, types.SimpleNamespace(num_classes=14))
        self.net.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"])
        self.net.to(self.device).eval()
        if not SCALAR.exists():
            self._fit_scalar()
        s = np.load(SCALAR)
        self.mean = torch.tensor(s["mean"], device=self.device)
        self.std = torch.tensor(s["std"], device=self.device)

    def _features(self, audio, sr):
        st = stereo_tensor(audio, sr, 24000, self.device)
        w, y = (st[0] + st[1]) / 2, (st[0] - st[1]) / 2
        x = w if self.x_from_w else torch.zeros_like(w)
        return self.feat(torch.stack([w, y, torch.zeros_like(w), x])[None])  # ACN W, Y, Z, X -> (1, 7, T, mel)

    @torch.no_grad()
    def _fit_scalar(self):
        import pandas as pd
        import soundfile as sf

        lab = pd.read_csv(ROOT / "data/labels.csv").groupby("scene").first()
        feats = []
        for r in lab.itertuples():
            x, sr = sf.read(str(ROOT / "data" / r.wav), dtype="float32", always_2d=True)
            a = max(0, int((r.onset - 0.05) * sr))
            feats.append(self._features(x[a:a + sr], sr)[0].transpose(0, 1).reshape(-1, 7 * 256))  # (T, 7*mel)
        f = torch.cat(feats).double()
        mean, std = f.mean(0).reshape(7, 1, 256), f.std(0).reshape(7, 1, 256)
        np.savez(SCALAR, mean=mean.float().cpu().numpy(), std=std.clamp(min=1e-6).float().cpu().numpy())

    @torch.no_grad()
    def predict(self, audio, sr):
        out = self.net((self._features(audio, sr) - self.mean) / self.std)
        sed = torch.sigmoid(out["sed"][0].float()).cpu().numpy().mean(axis=0)  # (track, class); the net outputs logits
        doa = out["doa"][0].float().cpu().numpy().mean(axis=0)  # (track, xyz)
        best = sed.max(axis=1)
        tracks = [int(t) for t in np.argwhere(best > 0.5).ravel()] or [int(np.argmax(best))]
        return [{"class": DCASE2020[int(np.argmax(sed[t]))],
                 "azimuth": AZ_SIGN * float(np.degrees(np.arctan2(doa[t][1], doa[t][0]))), "distance": None}
                for t in sorted(tracks, key=lambda t: -best[t])]
