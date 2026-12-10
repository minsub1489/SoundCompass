"""YAMNet (AudioSet, 16 kHz, TensorFlow/Keras), class only. Needs the TensorFlow venv (envs/audio-eval-tf).
Code from tensorflow/models research/audioset/yamnet, weights yamnet.h5. Scores of all 0.96 s patches are
averaged, as in the repo's inference.py."""
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")  # the repo code imports tf_keras (Keras 2 API)

import numpy as np
from scipy.signal import resample_poly

from adapters._common import REPOS, WEIGHTS, add_path, audioset_index, class_scores, pick_class


class Adapter:
    name = "YAMNet"

    def __init__(self, device="cuda"):
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must be set before TensorFlow initialises
        import tensorflow as tf

        for g in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(g, True)  # TF would otherwise reserve the whole GPU
        add_path(REPOS / "tf-models/research/audioset/yamnet")
        import params as yamnet_params
        import yamnet as yamnet_model

        self.tf = tf
        self.params = yamnet_params.Params()
        self.model = yamnet_model.yamnet_frames_model(self.params)
        self.model.load_weights(str(WEIGHTS / "yamnet.h5"))
        names = list(yamnet_model.class_names(str(REPOS / "tf-models/research/audioset/yamnet/yamnet_class_map.csv")))
        self.index = audioset_index(names, subset=True)  # its class map spells two speech labels differently
        self.device = device

    def vram_peak_mb(self):
        if self.device != "cuda" or not self.tf.config.list_physical_devices("GPU"):
            return None
        return self.tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2**20

    def predict(self, audio, sr):
        x = np.asarray(audio, np.float32).mean(axis=1)
        x = resample_poly(x, 1, sr // 16000).astype(np.float32) if sr != 16000 else x
        scores, _, _ = self.model(x)
        probs = self.tf.reduce_mean(scores, axis=0).numpy()
        return {"class": pick_class(probs, self.index), "scores": class_scores(probs, self.index), "azimuth": None, "distance": None}
