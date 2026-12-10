"""EAT-base fine-tuned on AudioSet-2M (16 kHz) via Hugging Face remote code, class only.
Preprocessing follows the model card (kaldi fbank 128, mean -4.268, std 4.569, 1024 frames)."""
import os
from pathlib import Path

import torch
import torchaudio

from adapters._common import WEIGHTS, audioset_index, audioset_labels, mono_tensor, class_scores, pick_class

os.environ.setdefault("HF_HOME", str(WEIGHTS.parents[1] / "hf-cache"))


class Adapter:
    repo = "worstchan/EAT-base_epoch30_finetune_AS2M"
    name = "EAT-base (AS2M)"

    def __init__(self, device="cuda"):
        # The repo's remote code targets transformers 4.x and fails to load under 5.x, so build its inner
        # nn.Module (eat_model.EAT) directly from the snapshot and load the safetensors weights.
        import importlib
        import json
        import sys
        import types

        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file

        d = Path(snapshot_download(self.repo))
        pkg = types.ModuleType("eat_remote")
        pkg.__path__ = [str(d)]
        sys.modules["eat_remote"] = pkg
        EAT = importlib.import_module("eat_remote.eat_model").EAT
        cfg = types.SimpleNamespace(**json.loads((d / "config.json").read_text()))
        self.device = torch.device(device)
        self.model = EAT(cfg)
        sd = {k.removeprefix("model."): v for k, v in load_file(str(d / "model.safetensors")).items()}
        self.model.load_state_dict(sd)
        self.model.to(self.device).eval()
        self.index = audioset_index(audioset_labels())

    @torch.no_grad()
    def predict(self, audio, sr):
        w = mono_tensor(audio, sr, 16000, self.device)
        w = w - w.mean()
        mel = torchaudio.compliance.kaldi.fbank(w, htk_compat=True, sample_frequency=16000, use_energy=False,
                                                window_type="hanning", num_mel_bins=128, dither=0.0, frame_shift=10)
        mel = torch.nn.functional.pad(mel, (0, 0, 0, max(0, 1024 - mel.shape[0])))[:1024]
        mel = ((mel - -4.268) / (4.569 * 2))[None, None]
        probs = torch.sigmoid(self.model(mel))[0].cpu().numpy()
        return {"class": pick_class(probs, self.index), "scores": class_scores(probs, self.index), "azimuth": None, "distance": None}
