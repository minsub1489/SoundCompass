"""Audio Spectrogram Transformer (AudioSet, 16 kHz) via Hugging Face transformers, class only."""
import os

import torch

from adapters._common import WEIGHTS, audioset_index, mono_tensor, class_scores, pick_class

os.environ.setdefault("HF_HOME", str(WEIGHTS.parents[1] / "hf-cache"))


class Adapter:
    repo = "MIT/ast-finetuned-audioset-10-10-0.4593"
    name = "AST (AudioSet 0.459)"

    def __init__(self, device="cuda"):
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.device = torch.device(device)
        self.fe = ASTFeatureExtractor.from_pretrained(self.repo)  # pads/truncates to 1024 frames (10.24 s)
        self.model = ASTForAudioClassification.from_pretrained(self.repo).to(self.device).eval()
        labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.index = audioset_index(labels)

    @torch.no_grad()
    def predict(self, audio, sr):
        x = mono_tensor(audio, sr, 16000, self.device)[0].cpu().numpy()  # the extractor works on numpy
        feats = self.fe(x, sampling_rate=16000, return_tensors="pt")["input_values"].to(self.device)
        probs = torch.sigmoid(self.model(feats).logits)[0].cpu().numpy()
        return {"class": pick_class(probs, self.index), "scores": class_scores(probs, self.index), "azimuth": None, "distance": None}
