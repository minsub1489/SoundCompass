"""Spatial-AST (BAT, ICML 2024): binaural 32 kHz -> AudioSet class (355-label subset), azimuth (1 deg bins),
elevation, distance (0-10 m in 0.5 m bins). https://github.com/zszheng147/Spatial-AST

Input handling copies the repo's dataset code: RMS-normalise to -14 dBFS, zero-pad to 10 s, identity "reverb"
(our scenes are already spatialised). Its azimuth is atan2(-dz, dx) in a -Z-forward frame (0 = right,
90 = front); AZ_SIGN/AZ_OFFSET turn that into ours (0 = front, +90 = right) and were checked on dry scenes.
"""
import csv

import numpy as np
import torch

from adapters._common import REPOS, WEIGHTS, audioset_index, in_repo, pick_class, stereo_tensor, pad_to

AZ_OFFSET, AZ_SIGN = 90.0, -1.0  # ours = AZ_OFFSET + AZ_SIGN * theirs


class Adapter:
    repo_dir = "Spatial-AST"
    module = "spatial_ast"
    ckpt = WEIGHTS / "spatialast/SpatialAST/finetuned.pth"
    name = "Spatial-AST"

    def __init__(self, device="cuda"):
        with in_repo(REPOS / self.repo_dir):
            mod = __import__(self.module)
            self.model = mod.build_AST(num_classes=355, drop_path_rate=0.1, num_cls_tokens=3)
        sd = torch.load(self.ckpt, map_location="cpu", weights_only=False)["model"]
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        assert not [k for k in missing if not k.startswith(("pos_embed",))], missing  # fixed sin-cos buffer only
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        with open(WEIGHTS / "spatialast/SpatialSoundQA/AudioSet/metadata/class_labels_indices_subset.csv", encoding="utf-8") as f:
            labels = [r["display_name"] for r in csv.DictReader(f)]
        self.index = audioset_index(labels, subset=True)
        self.delta = torch.ones(1, 2, 1, device=self.device)

    @torch.no_grad()
    def predict(self, audio, sr):
        x = stereo_tensor(audio, sr, 32000, self.device)
        rms = torch.sqrt(torch.mean(x ** 2))
        if rms > 0:
            x = x * (10 ** (-14 / 20) / rms)
        x = pad_to(x, 10.0, 32000)[None]
        cls, dist, az, el = self.model(x, self.delta)
        probs = torch.sigmoid(cls)[0].cpu().numpy()
        theirs = float(torch.argmax(az[0]))
        ours = (AZ_OFFSET + AZ_SIGN * theirs + 180.0) % 360.0 - 180.0
        return {"class": pick_class(probs, self.index), "azimuth": ours, "distance": 0.5 * float(torch.argmax(dist[0]))}
