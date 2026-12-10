"""Record the default output's WASAPI loopback to a WAV for a fixed time; t0 (perf_counter of sample 0) goes to <wav>.json.

Usage: python record_loopback.py out.wav seconds [FLOAT|PCM_16]
perf_counter is QPC on Windows, so it lines up with record.py's "recv" times from another process.
"""
import json
import sys
import time

import numpy as np
import pyaudiowpatch as pyaudio
import soundfile as sf

out, seconds = sys.argv[1], float(sys.argv[2])
subtype = sys.argv[3] if len(sys.argv) > 3 else "FLOAT"
pa = pyaudio.PyAudio()
dev = pa.get_default_wasapi_loopback()
sr, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])
block = sr // 100
stream = pa.open(format=pyaudio.paFloat32, channels=ch, rate=sr, input=True, input_device_index=dev["index"], frames_per_buffer=block)
n, t0 = 0, None
with sf.SoundFile(out, "w", samplerate=sr, channels=ch, subtype=subtype) as f:
    while n < seconds * sr:
        raw = stream.read(block, exception_on_overflow=False)
        now = time.perf_counter()
        x = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch)
        if t0 is None:
            t0 = now - len(x) / sr
        f.write(x)
        n += len(x)
stream.close()
pa.terminate()
json.dump({"t0": t0, "sr": sr, "channels": ch, "device": dev["name"], "frames": n}, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False)
print("recorded", n / sr, "s", ch, "ch", dev["name"])
