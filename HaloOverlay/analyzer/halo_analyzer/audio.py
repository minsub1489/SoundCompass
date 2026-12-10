"""Audio input: a WAV file (tests, replays) or WASAPI loopback of the default output device, cut into windows."""
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf


class FileSource:
    def __init__(self, path: Path, block_s: float = 0.01, realtime: bool = True):
        self.path, self.block_s, self.realtime = Path(path), block_s, realtime

    def __iter__(self) -> Iterator[tuple[np.ndarray, int]]:
        data, sr = sf.read(str(self.path), dtype="float32", always_2d=True)
        block = max(1, int(round(self.block_s * sr)))
        start = time.perf_counter()
        for i in range(0, len(data), block):
            if self.realtime:
                delay = i / sr - (time.perf_counter() - start)
                if delay > 0:
                    time.sleep(delay)
            yield data[i:i + block], sr


def default_render_id() -> str | None:
    """Id of the current default output device straight from Windows Core Audio (IMMDeviceEnumerator).

    PortAudio enumerates devices once per Pa_Initialize and its init is reference counted, so a second
    PyAudio() opened while a stream is alive still sees the startup device list.
    """
    import ctypes

    ole32 = ctypes.WinDLL("ole32")
    co_init = ole32.CoInitializeEx
    co_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    co_init.restype = ctypes.c_long
    co_uninit = ole32.CoUninitialize
    co_uninit.argtypes = []
    co_uninit.restype = None
    clsid_from_str = ole32.CLSIDFromString
    clsid_from_str.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p]
    clsid_from_str.restype = ctypes.c_long
    co_create = ole32.CoCreateInstance
    co_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    co_create.restype = ctypes.c_long
    co_task_mem_free = ole32.CoTaskMemFree
    co_task_mem_free.argtypes = [ctypes.c_void_p]
    co_task_mem_free.restype = None

    hr_init = co_init(None, 0)  # S_OK (0), S_FALSE (1), or RPC_E_CHANGED_MODE are all usable
    clsid, iid = (ctypes.c_byte * 16)(), (ctypes.c_byte * 16)()
    clsid_from_str("{BCDE0395-E52F-467C-8E3D-C4579291692E}", ctypes.byref(clsid))  # MMDeviceEnumerator
    clsid_from_str("{A95664D2-9614-4F35-A746-DE8DB63617E6}", ctypes.byref(iid))    # IMMDeviceEnumerator
    enumerator, device, text = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()

    def method(obj, index, *args):
        vtable = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *args)(vtable[index])

    try:
        if co_create(ctypes.byref(clsid), None, 23, ctypes.byref(iid), ctypes.byref(enumerator)) != 0:
            return None
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eConsole, &device), then IMMDevice::GetId(&text)
        if method(enumerator, 4, ctypes.c_int, ctypes.c_int, ctypes.c_void_p)(enumerator, 0, 0, ctypes.byref(device)) != 0:
            return None
        if method(device, 5, ctypes.c_void_p)(device, ctypes.byref(text)) != 0:
            return None
        return ctypes.wstring_at(text.value) if text.value else None
    finally:
        if text.value:
            co_task_mem_free(text)
        for obj in (device, enumerator):
            if obj:
                method(obj, 2)(obj)  # Release
        if hr_init in (0, 1):
            co_uninit()


SURROUND_MIN_CHANNELS = 6  # 5.1 and 7.1 are the surround layouts the analyzer understands


def select_loopback(devices: list[dict], default: dict | None) -> dict | None:
    """Pick the loopback endpoint that carries the most direction information.

    A non-default endpoint only receives audio routed to it, so the default wins whenever it already has
    6+ channels. When the default is stereo (the usual case: a game on a 2-channel monitor while a 7.1
    device exists), the highest-channel loopback wins instead.
    """
    candidates = [d for d in devices if int(d.get("maxInputChannels", 0) or 0) >= 1]
    default_channels = int(default.get("maxInputChannels", 0) or 0) if default else 0
    if default is not None and default_channels >= SURROUND_MIN_CHANNELS:
        default_index = default.get("index")
        return next((d for d in candidates if d.get("index") == default_index), default)
    surround = [d for d in candidates if int(d.get("maxInputChannels", 0) or 0) >= SURROUND_MIN_CHANNELS]
    if surround:
        return max(surround, key=lambda d: (int(d["maxInputChannels"]),
                                            float(d.get("defaultSampleRate", 0) or 0),
                                            d.get("index") == (default or {}).get("index")))
    if default is not None:
        return default
    return max(candidates, key=lambda d: int(d.get("maxInputChannels", 0) or 0)) if candidates else None


def _loopback_device(pa) -> tuple[dict, int | None]:
    """Best loopback through this PyAudio instance, with the index of the Windows default (for logging)."""
    default, default_index = None, None
    try:
        default = pa.get_default_wasapi_loopback()
        default_index = default.get("index")
    except (OSError, LookupError):
        pass
    lister = getattr(pa, "get_loopback_device_info_generator", None)
    devices = list(lister()) if lister is not None else []
    device = select_loopback(devices, default)
    if device is None:
        raise LookupError("no WASAPI loopback device")
    return device, default_index


class LoopbackSource:
    """WASAPI loopback (PyAudioWPatch), preferring the multichannel endpoint.

    The Windows default wins when it already has 6+ channels; otherwise the loopback with the most channels
    is used, so a 7.1 device is captured even while a 2-channel monitor is the default output. Reopened when
    the default device changes (checked every check_s through Core Audio) or a read fails (WASAPI invalidates
    the stream when the device or its format changes). Each reopen tears PortAudio down completely, so the new
    instance enumerates devices again.
    """

    def __init__(self, block_s: float = 0.01, check_s: float = 1.0, retry_s: float = 0.5, backend=None,
                 default_id=default_render_id, stop_event=None):
        self.block_s, self.check_s, self.retry_s = block_s, check_s, retry_s
        self.backend, self.default_id, self.stop_event = backend, default_id, stop_event

    def __iter__(self) -> Iterator[tuple[np.ndarray, int]]:
        pyaudio = self.backend
        if pyaudio is None:
            import pyaudiowpatch as pyaudio

        while not (self.stop_event is not None and self.stop_event.is_set()):
            device_id = self.default_id()
            pa = pyaudio.PyAudio()
            stream = None
            try:
                device, default_index = _loopback_device(pa)
                sr, channels = int(device["defaultSampleRate"]), int(device["maxInputChannels"])
                if sr <= 0 or channels < 1:
                    raise ValueError(f"invalid loopback device format: sr={sr}, channels={channels}")
                log = (f"halo_analyzer: capturing loopback of {device.get('name', device.get('index'))!r} "
                       f"({channels} ch, {sr} Hz)")
                if channels >= SURROUND_MIN_CHANNELS and default_index is not None \
                        and device.get("index") != default_index:
                    log += "; the Windows default output is another device, route the game audio here"
                print(log, file=sys.stderr, flush=True)
                block = max(1, int(round(self.block_s * sr)))
                stream = pa.open(format=pyaudio.paFloat32, channels=channels, rate=sr, input=True,
                                 input_device_index=device["index"], frames_per_buffer=block)
                checked = time.perf_counter()
                while not (self.stop_event is not None and self.stop_event.is_set()):
                    raw = stream.read(block, exception_on_overflow=False)
                    yield np.frombuffer(raw, dtype=np.float32).reshape(-1, channels), sr
                    if time.perf_counter() - checked >= self.check_s:
                        checked = time.perf_counter()
                        if self.default_id() != device_id:
                            break
            except (OSError, LookupError, ValueError, KeyError):
                if self.stop_event is not None and self.stop_event.is_set():
                    break
                time.sleep(self.retry_s)  # device gone or format changed: reopen whatever is default now
            finally:
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
                pa.terminate()


class Windower:
    """Overlapping windows of window_s, one every hop_s. A change of rate or channel count starts over."""

    def __init__(self, window_s: float = 1.0, hop_s: float = 0.1):
        if window_s <= 0 or hop_s <= 0:
            raise ValueError(f"window_s and hop_s must be > 0, got {window_s}, {hop_s}")
        self.window_s, self.hop_s = window_s, hop_s
        self.format = None
        self._ring = np.zeros((0, 0), np.float32)
        self._pos = 0
        self._fill = 0
        self.total = 0
        self.next_emit = 0

    def _tail(self, n: int) -> np.ndarray:
        """Read the newest n samples in chronological order without mutating the ring."""
        cap = len(self._ring)
        start = (self._pos - n) % cap
        if start + n <= cap:
            return self._ring[start:start + n].copy()
        first = cap - start
        out = np.empty((n, self._ring.shape[1]), np.float32)
        out[:first] = self._ring[start:]
        out[first:] = self._ring[:n - first]
        return out

    def push(self, block: np.ndarray, sr: int) -> list[np.ndarray]:
        if sr <= 0:
            raise ValueError(f"sample rate must be > 0, got {sr}")
        block = np.asarray(block, dtype=np.float32)
        if len(block) == 0:
            return []
        if block.ndim == 1:
            block = block[:, None]
        window, hop = int(round(self.window_s * sr)), int(round(self.hop_s * sr))
        if window <= 0 or hop <= 0:
            raise ValueError(f"window and hop samples must be > 0, got {window}, {hop}")
        ch = block.shape[1]
        n = len(block)
        if self.format != (sr, ch):
            self.format = (sr, ch)
            cap = max(window + hop, 2 * window, window + n)
            self._ring = np.zeros((cap, ch), np.float32)
            self._pos = 0
            self._fill = 0
            self.total, self.next_emit = 0, window
        elif window + n > len(self._ring):
            keep = min(self._fill, window)
            tail = self._tail(keep) if keep else np.zeros((0, ch), np.float32)
            new_cap = max(len(self._ring) * 2, window + n)
            self._ring = np.zeros((new_cap, ch), np.float32)
            if keep:
                self._ring[:keep] = tail
            self._pos = keep % new_cap
            self._fill = keep

        cap = len(self._ring)
        first = min(n, cap - self._pos)
        self._ring[self._pos:self._pos + first] = block[:first]
        if first < n:
            self._ring[:n - first] = block[first:]
        self._pos = (self._pos + n) % cap
        self._fill = min(cap, self._fill + n)
        self.total += n

        out = []
        while self.total >= self.next_emit:
            lag = self.total - self.next_emit
            if self._fill >= window + lag:
                end = (self._pos - lag) % cap
                start = (end - window) % cap
                if start + window <= cap:
                    out.append(self._ring[start:start + window].copy())
                else:
                    part = cap - start
                    w = np.empty((window, ch), np.float32)
                    w[:part] = self._ring[start:]
                    w[part:] = self._ring[:window - part]
                    out.append(w)
            self.next_emit += hop
        return out


class RealtimeWindows:
    """Bounded real-time policy: when analysis falls behind, keep the newest window and drop stale ones.

    A dropped window is stale because the next window already contains its newest audio (1 s window, 100 ms hop).
    The drop count is kept for logging and tests.
    """

    def __init__(self, max_queued: int = 1):
        self.max_queued = max(1, int(max_queued))
        self.dropped = 0

    def latest(self, windows: list[np.ndarray]) -> list[np.ndarray]:
        if len(windows) <= self.max_queued:
            return windows
        dropped = len(windows) - self.max_queued
        self.dropped += dropped
        print(f"halo_analyzer: dropped {dropped} stale window(s), keeping the newest {self.max_queued}", file=sys.stderr)
        return windows[-self.max_queued:]
