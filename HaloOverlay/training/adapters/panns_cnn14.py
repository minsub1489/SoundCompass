"""PANNs CNN14 (AudioSet, 32 kHz), class only. https://github.com/qiuqiangkong/audioset_tagging_cnn"""
import torch

from adapters._common import REPOS, WEIGHTS, add_path, audioset_index, audioset_labels, mono_tensor, pad_to, class_scores, pick_class


class Adapter:
    arch = "Cnn14"
    ckpt = "Cnn14_mAP=0.431.pth"
    name = "PANNs CNN14"
    pad_s = None  # zero-pad to this many seconds (None = feed the 1 s chunk as is); None won on validation scenes (0.221 vs 0.188)

    def __init__(self, device="cuda"):
        add_path(REPOS / "audioset_tagging_cnn/pytorch")
        import models

        self.device = torch.device(device)
        self.model = getattr(models, self.arch)(sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64,
                                                fmin=50, fmax=14000, classes_num=527)
        sd = torch.load(WEIGHTS / "panns" / self.ckpt, map_location="cpu", weights_only=False)["model"]
        self.model.load_state_dict(sd)
        self.model.to(self.device).eval()
        self.index = audioset_index(audioset_labels())

    @torch.no_grad()
    def predict(self, audio, sr):
        x = mono_tensor(audio, sr, 32000, self.device)
        x = pad_to(x, self.pad_s, 32000) if self.pad_s else x
        probs = self.model(x)["clipwise_output"][0].cpu().numpy()
        return {"class": pick_class(probs, self.index), "scores": class_scores(probs, self.index), "azimuth": None, "distance": None}
