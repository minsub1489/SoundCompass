"""H5: is there a front/back cue in the HRTF render at all? Same noise at az and its mirror 180-az (sweep files):
spectral difference of the ear signals per band. With a known source this cue is usable; with unknown source
spectra it is confounded with the source's own colour. Read only (diagnosis/sweep)."""
from pathlib import Path
import numpy as np, soundfile as sf
SW = Path(__file__).resolve().parent / "sweep"
bands = [(200, 1000), (1000, 3000), (3000, 6000), (6000, 10000), (10000, 16000)]
def bandpow(x, sr):
    X = np.abs(np.fft.rfft(x, axis=0)) ** 2; f = np.fft.rfftfreq(len(x), 1 / sr)
    return np.array([10 * np.log10(X[(f >= a) & (f < b)].sum(0).sum() + 1e-20) for a, b in bands])
for lay in ("binaural", "pan"):
    print(f"{lay}: front-minus-rear level per band {bands} (dB), same noise burst, mirrored azimuth")
    for az in (0, 30, 60):
        rear = 180 - az if az else -180
        a, sr = sf.read(str(SW / f"{lay}_noise_{az:+04d}.wav"), always_2d=True)
        b, _ = sf.read(str(SW / f"{lay}_noise_{rear:+04d}.wav"), always_2d=True)
        print(f"  az {az:+4d} vs {rear:+4d}:", np.round(bandpow(a, sr) - bandpow(b, sr), 1))
