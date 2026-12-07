import numpy as np
import soundfile as sf

from halo_analyzer.audio import FileSource, RealtimeWindows, Windower


def test_file_source_blocks(tmp_path):
    data = np.random.default_rng(0).uniform(-0.5, 0.5, (24000, 2)).astype(np.float32)
    path = tmp_path / "a.wav"
    sf.write(path, data, 48000, subtype="FLOAT")
    blocks = list(FileSource(path, realtime=False))
    assert all(sr == 48000 for _, sr in blocks)
    joined = np.concatenate([b for b, _ in blocks])
    assert joined.shape == (24000, 2)
    assert np.allclose(joined, data)


def test_windower_hops():
    w = Windower(1.0, 0.1)
    rng = np.random.default_rng(1)
    stream = rng.standard_normal((48000 * 5 // 2, 2)).astype(np.float32)
    windows = []
    for i in range(250):
        windows += w.push(stream[i * 480:(i + 1) * 480], 48000)
    assert len(windows) == 16
    assert all(x.shape == (48000, 2) for x in windows)
    assert np.array_equal(windows[1][:-4800], windows[0][4800:])
    assert np.array_equal(windows[-1], stream[-48000:])


def test_channel_change_resets():
    w = Windower(1.0, 0.1)
    out = []
    for _ in range(90):
        out += w.push(np.zeros((480, 2), np.float32), 48000)
    assert out == []
    for _ in range(99):
        assert w.push(np.zeros((480, 8), np.float32), 48000) == []
    last = w.push(np.zeros((480, 8), np.float32), 48000)
    assert len(last) == 1 and last[0].shape == (48000, 8)


def test_windower_validation_empty_and_large_block():
    import pytest

    with pytest.raises(ValueError):
        Windower(0.0, 0.1)
    with pytest.raises(ValueError):
        Windower(1.0, 0.0)

    w_small = Windower(1.0, 0.1)
    w_large = Windower(1.0, 0.1)
    rng = np.random.default_rng(7)
    stream = rng.standard_normal((48000 * 3, 2)).astype(np.float32)

    assert w_small.push(np.zeros((0, 2), np.float32), 48000) == []
    assert w_small.push(np.zeros(0, np.float32), 48000) == []
    assert w_small.format is None

    small_out = []
    for i in range(0, len(stream), 480):
        small_out += w_small.push(stream[i:i + 480], 48000)
        if i == 48000:
            assert w_small.push(np.zeros((0, 2), np.float32), 48000) == []
    large_out = w_large.push(stream, 48000)
    assert len(small_out) == len(large_out) == 21
    for a, b in zip(small_out, large_out):
        assert np.array_equal(a, b)


def test_realtime_policy_keeps_only_the_latest_windows():
    policy = RealtimeWindows()
    windows = [np.full((1, 1), i, np.float32) for i in range(4)]
    assert policy.latest(windows[:1]) == windows[:1]
    kept = policy.latest(windows)
    assert len(kept) == 1 and kept[0] is windows[-1]
    assert policy.dropped == 3


def test_process_stream_drops_backlog_instead_of_processing_it():
    from halo_analyzer.__main__ import process_stream

    class Source:
        def __iter__(self):
            yield np.zeros((48000 * 2, 2), np.float32), 48000  # one block holding two seconds

    class Analyzer:
        def __init__(self):
            self.calls = 0

        def process(self, window, sr, t):
            self.calls += 1
            return "stereo", []

    class Receiver:
        def send(self, payload):
            pass

    analyzer = Analyzer()
    policy = process_stream(Source(), Windower(), analyzer, Receiver(), clock=lambda: 0.0)
    assert analyzer.calls == 1  # 11 windows were completed; only the newest is analysed
    assert policy.dropped == 10


def test_process_stream_skips_stale_audio_when_analysis_is_slow():
    from halo_analyzer.__main__ import process_stream

    class Source:
        def __iter__(self):
            for _ in range(500):  # five seconds in 10 ms blocks, like loopback
                yield np.zeros((480, 2), np.float32), 48000

    class SlowAnalyzer:
        def __init__(self, now):
            self.now, self.calls = now, 0

        def process(self, window, sr, t):
            self.calls += 1
            self.now["t"] += 0.6  # analysis takes six hops
            return "stereo", []

    class Receiver:
        def send(self, payload):
            pass

    now = {"t": 0.0}
    analyzer = SlowAnalyzer(now)
    policy = process_stream(Source(), Windower(), analyzer, Receiver(), clock=lambda: now["t"])
    assert analyzer.calls < 12  # without catch-up this would process all 41 windows
    assert policy.dropped > 20
