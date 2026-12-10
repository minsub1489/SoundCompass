"""PSELDNets (Hu et al. 2025): SELD nets pre-trained on large synthetic FOA data, 170 AudioSet-named classes.
https://github.com/Jinbo-Hu/PSELDNets, checkpoints from huggingface.co/datasets/Jinbo-HU/PSELDNets.

The checkpoints expect 4-channel FOA (ACN order W, Y, Z, X) -> logmel + intensity vector at 24 kHz. Game
output is stereo, so a pseudo-FOA is built the way stereo DCASE 2025 systems did: W = (L+R)/2,
Y = (L-R)/2 (left-right dipole), X = Z = 0. The networks only accept 5 s or 10 s inputs: the chunk is
zero-padded to 10 s and only the frames that hold the chunk are read. DCASE frame: x front, y left.
Subclasses choose the method (multi_accdoa / einv2 / accdoa), backbone and checkpoint.
"""
import csv

import numpy as np
import torch

from adapters._common import AUDIOSET_MAP, REPOS, WEIGHTS, add_path, stereo_tensor

REPO = REPOS / "PSELDNets"
AZ_SIGN = -1.0  # DCASE azimuth is + = left, ours is + = right (checked on dry scenes)
NC = 170


def _our_class_of():
    with open(WEIGHTS / "pseldnets/dataset/cls_indices_test.tsv", encoding="utf-8") as f:
        names = [row[2] for row in csv.reader(f, delimiter="\t")]
    assert len(names) == NC, len(names)
    ours = {n: c for c, ns in AUDIOSET_MAP.items() for n in ns}
    return [ours.get(n) for n in names]  # PSELDNets class index -> our class or None


class Adapter:
    method, backbone, model_yaml, ckpt = "multi_accdoa", "HTSAT", "htsat.yaml", "mACCDOA-HTSAT-0.567.ckpt"
    name = "PSELDNets mACCDOA-HTSAT"
    x_from_w = True  # X = W (assume the front hemisphere); X = 0 suits CNN14/PaSST better (first 60 test scenes)

    def __init__(self, device="cuda"):
        from omegaconf import OmegaConf

        add_path(REPO / "src")
        import models
        from utils.feature import LogmelIV_Extractor

        cfg = OmegaConf.create({"data": OmegaConf.load(REPO / "configs/data/default.yaml"),
                                "adapt": OmegaConf.load(REPO / "configs/adapt/default.yaml"),
                                "model": OmegaConf.load(REPO / "configs/model" / self.model_yaml)})
        kwargs = dict(cfg.model.kwargs, audioset_pretrain=False, pretrained_path=None)  # weights come from the checkpoint below
        self.device = torch.device(device)
        self.feat = LogmelIV_Extractor(cfg)
        self.net = vars(getattr(models, self.method))[self.backbone](cfg, NC, 7, **kwargs)
        sd = torch.load(WEIGHTS / "pseldnets/model" / self.ckpt, map_location="cpu", weights_only=False)["state_dict"]
        net_sd = {k.split("net.", 1)[1].removeprefix("_orig_mod."): v for k, v in sd.items() if k.startswith("net.")}
        missing, unexpected = self.net.load_state_dict(net_sd, strict=False)
        assert not missing and not unexpected, (missing[:5], unexpected[:5])
        self.feat.to(self.device).eval()
        self.net.to(self.device).eval()
        self.cls = _our_class_of()

    def _pred(self, cls_idx, xyz, dist=None):
        x, y = float(xyz[0]), float(xyz[1])
        return {"class": self.cls[int(cls_idx)], "azimuth": AZ_SIGN * float(np.degrees(np.arctan2(y, x))), "distance": dist}

    @torch.no_grad()
    def predict(self, audio, sr):
        st = stereo_tensor(audio, sr, 24000, self.device)
        n = st.shape[-1]
        w, yy = (st[0] + st[1]) / 2, (st[0] - st[1]) / 2
        x = w if self.x_from_w else torch.zeros_like(w)
        foa = torch.stack([w, yy, torch.zeros_like(w), x])  # ACN: W, Y, Z, X
        foa = torch.nn.functional.pad(foa, (0, 10 * 24000 - n))[None]
        out = self.net(self.feat(foa))
        frames = max(1, int(np.ceil(n / 24000 / 0.1)))  # 100 ms label frames that hold real audio
        return getattr(self, f"_decode_{self.method}")(out, frames)

    def _decode_multi_accdoa(self, out, frames):
        o = out["multi_accdoa"][0, :frames].reshape(frames, 3, 3, NC).float().cpu().numpy()  # frame, track, xyz, class
        act = np.linalg.norm(o, axis=2).mean(axis=0)  # (track, class)
        picks = [tuple(i) for i in np.argwhere(act > 0.5)] or [np.unravel_index(int(np.argmax(act)), act.shape)]
        picks = sorted(picks, key=lambda tc: -act[tc])[:3]
        return [self._pred(c, o[:, t, :, c].mean(axis=0)) for t, c in picks]

    def _decode_accdoa(self, out, frames):
        o = out["accdoa"][0, :frames].reshape(frames, 3, NC).float().cpu().numpy()  # frame, xyz, class
        act = np.linalg.norm(o, axis=1).mean(axis=0)
        picks = [int(i) for i in np.argwhere(act > 0.5).ravel()] or [int(np.argmax(act))]
        picks = sorted(picks, key=lambda c: -act[c])[:3]
        return [self._pred(c, o[:, :, c].mean(axis=0)) for c in picks]

    def _decode_einv2(self, out, frames):
        sed = torch.sigmoid(out["sed"][0, :frames].float()).cpu().numpy().mean(axis=0)  # (track, class)
        doa = out["doa"][0, :frames].float().cpu().numpy().mean(axis=0)  # (track, xyz)
        best = sed.max(axis=1)
        tracks = [int(t) for t in np.argwhere(best > 0.5).ravel()] or [int(np.argmax(best))]
        return [self._pred(int(np.argmax(sed[t])), doa[t]) for t in sorted(tracks, key=lambda t: -best[t])]
