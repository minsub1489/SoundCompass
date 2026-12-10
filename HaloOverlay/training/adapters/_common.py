"""Shared helpers for the model adapters: repo paths, resampling, AudioSet -> SoundCompass class mapping."""
import contextlib
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPOS = ROOT / "repos"      # git clones of the model repos (laptop job folder)
WEIGHTS = ROOT / "weights"  # downloaded checkpoints

# Throwable was split by sound into Whoosh / MetalHit / Hiss (2026-11-26). Impact was split into Thud / Scrape too,
# but Thud pulled other classes in and the split was reverted.
CLASSES = ["Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot", "Hiss", "Impact", "Item",
           "MetalHit", "Reload", "Vehicle", "Voice", "Whoosh"]

# AudioSet ontology display names (exact) grouped into the evaluation classes. Labels not listed are ignored.
AUDIOSET_MAP = {
    "Gunshot": ["Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Cap gun"],
    "Explosion": ["Explosion", "Boom", "Eruption", "Fireworks", "Firecracker", "Burst, pop"],
    "Footstep": ["Walk, footsteps", "Run", "Shuffle"],
    "Reload": ["Mechanisms", "Ratchet, pawl", "Clicking", "Gears", "Clickety-clack", "Tick"],
    "Vehicle": ["Vehicle", "Motor vehicle (road)", "Car", "Car passing by", "Race car, auto racing", "Truck", "Bus",
                "Motorcycle", "Traffic noise, roadway noise", "Helicopter", "Aircraft", "Engine",
                "Light engine (high frequency)", "Medium engine (mid frequency)", "Heavy engine (low frequency)",
                "Idling", "Accelerating, revving, vroom", "Skidding", "Tire squeal", "Vehicle horn, car horn, honking"],
    "Voice": ["Speech", "Male speech, man speaking", "Female speech, woman speaking", "Conversation",
              "Narration, monologue", "Shout", "Yell", "Chatter", "Hubbub, speech noise, speech babble"],
    "GlassBreak": ["Glass", "Shatter", "Chink, clink", "Breaking"],
    "Door": ["Door", "Slam", "Sliding door", "Squeak", "Creak", "Cupboard open or close"],
    "Dog": ["Dog", "Bark", "Yip", "Howl", "Bow-wow", "Growling", "Whimper (dog)", "Canidae, dogs, wolves"],
    "Whoosh": ["Whoosh, swoosh, swish", "Arrow"],
    "MetalHit": ["Clang", "Clatter", "Jingle, tinkle"],
    "Hiss": ["Hiss", "Spray", "Steam"],
    "Impact": ["Thump, thud", "Thunk", "Hammer", "Knock", "Wood", "Bouncing", "Basketball bounce",
               "Smash, crash", "Whack, thwack", "Tap", "Chop", "Crack", "Scrape", "Rub"],
    "Alarm": ["Alarm", "Siren", "Civil defense siren", "Police car (siren)", "Ambulance (siren)",
              "Fire engine, fire truck (siren)", "Emergency vehicle", "Alarm clock", "Fire alarm",
              "Smoke detector, smoke alarm", "Bell", "Buzzer", "Telephone bell ringing", "Ringtone", "Car alarm"],
    "Fire": ["Fire", "Crackle", "Sizzle"],
    "Item": ["Zipper (clothing)", "Tearing", "Rustle", "Crumpling, crinkling"],
}

# Text prompts for zero-shot (CLAP-style) models
PROMPTS = {
    "Gunshot": ["a gunshot", "gunfire", "a machine gun firing"],
    "Explosion": ["an explosion", "a bomb exploding", "a grenade explosion"],
    "Footstep": ["footsteps", "a person walking", "boots walking on gravel"],
    "Reload": ["a gun being reloaded", "a magazine clicking into a rifle", "a gun bolt being racked"],
    "Vehicle": ["a car driving by", "a vehicle engine", "a helicopter flying"],
    "Voice": ["people talking", "a man speaking", "a conversation"],
    "GlassBreak": ["glass breaking", "a window shattering"],
    "Door": ["a door opening", "a door closing", "a creaking door"],
    "Dog": ["a dog barking", "a dog growling"],
    "Whoosh": ["an object thrown with a whoosh", "a fast swoosh", "something swishing through the air"],
    "MetalHit": ["a metal canister bouncing on the ground", "a metallic clank", "a grenade pin clicking"],
    "Hiss": ["a smoke grenade hissing", "gas hissing", "steam hissing"],
    "Impact": ["a heavy thud on the floor", "a body falling", "hammering a nail", "furniture being dragged",
               "a chair scraping the floor"],
    "Alarm": ["an alarm ringing", "a siren wailing", "a bell ringing"],
    "Fire": ["fire burning", "flames crackling"],
    "Item": ["a zipper", "a bandage being torn", "rummaging through a medical kit"],
}


@contextlib.contextmanager
def in_repo(p):
    """Import/load inside a repo: some repos read files by relative path at import time."""
    add_path(p)
    old = os.getcwd()
    os.chdir(p)
    try:
        yield
    finally:
        os.chdir(old)


def add_path(p):
    p = str(p)
    if p not in sys.path:
        sys.path.insert(0, p)


def audioset_index(labels, subset=False):
    """labels: the model's AudioSet names in output order -> {class: [indices]}. Fails on a typo unless the
    model uses a label subset (subset=True): absent names are dropped, and a class left with no label is
    left out (the model can never predict it)."""
    pos = {name: i for i, name in enumerate(labels)}
    missing = [n for names in AUDIOSET_MAP.values() for n in names if n not in pos]
    assert subset or not missing, f"AudioSet names not in model labels: {missing}"
    index = {c: [pos[n] for n in AUDIOSET_MAP[c] if n in pos] for c in CLASSES}
    return {c: v for c, v in index.items() if v}


def pick_class(probs, index):
    """Class whose best mapped AudioSet label scores highest."""
    probs = np.asarray(probs)
    return max(index, key=lambda c: float(probs[index[c]].max()))


def class_scores(probs, index):
    """Per-class probability: the best mapped AudioSet label of each class (pick_class picks the max of these)."""
    probs = np.asarray(probs)
    return {c: float(probs[index[c]].max()) for c in index}


def pad_to(x, seconds, sr):
    """Zero-pad (..., n) at the end to `seconds`, the way the AudioSet models saw short clips in training.
    The AudioSet CNNs break on 1 s inputs (EfficientAT outputs ~1.0 for all 527 labels); repeating the chunk
    instead makes it periodic and the models hear a clock ticking."""
    import torch

    n = int(seconds * sr)
    return torch.nn.functional.pad(x, (0, max(0, n - x.shape[-1])))


def audioset_labels():
    """The 527 AudioSet display names in the standard output order (from the PANNs metadata csv)."""
    import csv

    with open(REPOS / "audioset_tagging_cnn/metadata/class_labels_indices.csv", encoding="utf-8") as f:
        return [r["display_name"] for r in csv.DictReader(f)]


def mono_tensor(audio, sr, target_sr, device):
    """(samples, ch) numpy -> (1, samples) float32 tensor at target_sr on device (resampled on that device)."""
    import torch
    import torchaudio.functional as AF

    x = torch.from_numpy(np.ascontiguousarray(np.asarray(audio, np.float32).mean(axis=1)))[None].to(device)
    return AF.resample(x, sr, target_sr) if sr != target_sr else x


def stereo_tensor(audio, sr, target_sr, device):
    """(samples, ch) numpy -> (ch, samples) float32 tensor at target_sr on device."""
    import torch
    import torchaudio.functional as AF

    x = torch.from_numpy(np.ascontiguousarray(np.asarray(audio, np.float32).T)).to(device)
    return AF.resample(x, sr, target_sr) if sr != target_sr else x
