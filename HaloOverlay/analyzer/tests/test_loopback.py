import itertools
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from halo_analyzer.audio import LoopbackSource, default_render_id


class FakeWorld:
    """The default output device and what PortAudio would report for it; reads can be made to fail."""

    def __init__(self):
        self.device = {"index": 1, "name": "Headphones [Loopback]", "defaultSampleRate": 48000.0, "maxInputChannels": 2}
        self.extra_devices = []
        self.device_id = "headphones"
        self.fail_next_read = False
        self.opened = []

    def backend(self):
        world = self

        class Stream:
            def __init__(self, channels):
                self.channels = channels

            def read(self, frames, exception_on_overflow=False):
                if world.fail_next_read:
                    world.fail_next_read = False
                    raise OSError(-9999, "Unanticipated host error")
                return np.full(frames * self.channels, 0.25, np.float32).tobytes()

            def close(self):
                pass

        class PyAudio:
            def __init__(self):
                self.device = dict(world.device)  # snapshot at init, like PortAudio's device cache

            def get_default_wasapi_loopback(self):
                return self.device

            def get_loopback_device_info_generator(self):
                return iter([dict(d) for d in world.extra_devices] + [dict(self.device)])

            def open(self, format, channels, rate, input, input_device_index, frames_per_buffer):
                names = {d["index"]: d["name"] for d in world.extra_devices + [self.device]}
                world.opened.append((names.get(input_device_index, self.device["name"]), channels, rate))
                return Stream(channels)

            def terminate(self):
                pass

        return SimpleNamespace(PyAudio=PyAudio, paFloat32=1)


def test_reopens_when_default_device_changes():
    world = FakeWorld()
    source = LoopbackSource(check_s=0.0, retry_s=0.0, backend=world.backend(), default_id=lambda: world.device_id)
    blocks = iter(source)
    assert next(blocks)[0].shape[1] == 2
    world.device = {"index": 7, "name": "Speakers 7.1 [Loopback]", "defaultSampleRate": 44100.0, "maxInputChannels": 8}
    world.device_id = "speakers"
    shapes = [(b.shape[1], sr) for b, sr in itertools.islice(blocks, 5)]
    assert (8, 44100) in shapes
    assert world.opened[-1] == ("Speakers 7.1 [Loopback]", 8, 44100)


def test_prefers_multichannel_loopback_when_default_is_stereo():
    world = FakeWorld()
    world.extra_devices = [{"index": 9, "name": "Speakers 7.1 [Loopback]",
                            "defaultSampleRate": 48000.0, "maxInputChannels": 8}]
    source = LoopbackSource(check_s=60.0, retry_s=0.0, backend=world.backend(), default_id=lambda: world.device_id)
    block, sr = next(iter(source))
    assert block.shape[1] == 8 and sr == 48000
    assert world.opened[-1] == ("Speakers 7.1 [Loopback]", 8, 48000)


def test_default_surround_device_wins_over_another_multichannel_endpoint():
    world = FakeWorld()
    world.device = {"index": 3, "name": "Default 5.1 [Loopback]", "defaultSampleRate": 48000.0, "maxInputChannels": 6}
    world.extra_devices = [{"index": 9, "name": "Other 7.1 [Loopback]",
                            "defaultSampleRate": 48000.0, "maxInputChannels": 8}]
    source = LoopbackSource(check_s=60.0, retry_s=0.0, backend=world.backend(), default_id=lambda: world.device_id)
    assert next(iter(source))[0].shape[1] == 6
    assert world.opened[-1] == ("Default 5.1 [Loopback]", 6, 48000)


def test_read_error_reopens_instead_of_crashing():
    world = FakeWorld()
    source = LoopbackSource(check_s=60.0, retry_s=0.0, backend=world.backend(), default_id=lambda: world.device_id)
    blocks = iter(source)
    next(blocks)
    world.fail_next_read = True
    assert len(list(itertools.islice(blocks, 3))) == 3
    assert len(world.opened) == 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Core Audio")
def test_default_render_id_is_a_device_id():
    device_id = default_render_id()
    assert device_id is None or device_id.startswith("{")


def test_lookup_error_retries_instead_of_crashing():
    attempts = 0
    terminated = 0

    class Stream:
        def read(self, frames, exception_on_overflow=False):
            return np.zeros(frames * 2, np.float32).tobytes()

        def close(self):
            pass

    class PyAudio:
        def get_default_wasapi_loopback(self):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise LookupError("no loopback analogue yet")
            return {"index": 1, "defaultSampleRate": 48000.0, "maxInputChannels": 2}

        def open(self, format, channels, rate, input, input_device_index, frames_per_buffer):
            return Stream()

        def terminate(self):
            nonlocal terminated
            terminated += 1

    backend = SimpleNamespace(PyAudio=PyAudio, paFloat32=1)
    source = LoopbackSource(check_s=60.0, retry_s=0.0, backend=backend, default_id=lambda: "dev")
    blocks = iter(source)
    block, sr = next(blocks)
    assert block.shape[1] == 2 and sr == 48000
    assert attempts == 2 and terminated == 1


def test_stream_close_error_still_terminates_portaudio():
    terminated = 0
    reads = 0

    class Stream:
        def read(self, frames, exception_on_overflow=False):
            nonlocal reads
            reads += 1
            if reads == 2:
                raise OSError(-9999, "device unplugged")
            return np.zeros(frames * 2, np.float32).tobytes()

        def close(self):
            raise OSError(-9999, "close failed after unplug")

    class PyAudio:
        def get_default_wasapi_loopback(self):
            return {"index": 1, "defaultSampleRate": 48000.0, "maxInputChannels": 2}

        def open(self, format, channels, rate, input, input_device_index, frames_per_buffer):
            return Stream()

        def terminate(self):
            nonlocal terminated
            terminated += 1

    backend = SimpleNamespace(PyAudio=PyAudio, paFloat32=1)
    source = LoopbackSource(check_s=60.0, retry_s=0.0, backend=backend, default_id=lambda: "dev")
    assert len(list(itertools.islice(source, 2))) == 2
    assert terminated == 2
