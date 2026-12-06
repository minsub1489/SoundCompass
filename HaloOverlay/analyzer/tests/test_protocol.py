import json
import socket

import pytest

from halo_analyzer.protocol import Event, Sender, encode


def test_encode_matches_spec():
    event = Event(17, "Gunshot", 0.82, 35.0, 0.2, 0.7, dist_bin="mid", dist_src="level")
    message = json.loads(encode([event], "stereo", 1234.5))
    assert message == {
        "v": 1, "src": "model", "mode": "stereo", "t": 1234.5,
        "events": [{"id": 17, "cls": "Gunshot", "conf": 0.82, "az": 35.0, "fb": 0.2, "dist_m": None,
                    "dist_bin": "mid", "dist_src": "level", "elev_m": None, "level": 0.7}],
    }


def test_encode_rejects_unknown_class():
    with pytest.raises(ValueError):
        encode([Event(1, "Other", 1.0, 0.0, 0.0, 0.5)], "stereo", 0.0)


def test_encode_pending_event_and_non_pending_omits_flag():
    normal = json.loads(encode([Event(1, "Door", 0.9, 10.0, 1.0, 0.5)], "surround", 1.0))
    assert "pending" not in normal["events"][0]
    pending = json.loads(encode([Event(0, "Other", 0.0, -30.0, 0.0, 0.4, pending=True)], "stereo", 1.1))
    assert pending["events"][0]["cls"] == "Other"
    assert pending["events"][0]["pending"] is True


def test_sender_reaches_all_ports():
    receivers = []
    for port in (47861, 47862):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("127.0.0.1", port))
        s.settimeout(2)
        receivers.append(s)
    try:
        with Sender([47861, 47862]) as sender:
            sender.send(b"x")
        assert sender.socket is None
        sender.send(b"after-close")
        assert [s.recv(16) for s in receivers] == [b"x", b"x"]
    finally:
        for s in receivers:
            s.close()


def test_cli_config_and_port_validation(tmp_path):
    from halo_analyzer.__main__ import load_config, parse_ports

    with pytest.raises(SystemExit, match="not found"):
        load_config(tmp_path / "missing.json")
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text('{"unknown_key": 1}', encoding="utf-8")
    with pytest.raises(SystemExit, match="unknown config keys"):
        load_config(bad_cfg)
    assert parse_ports("47800, 47801") == [47800, 47801]
    for bad in ("", "0", "65536", "abc"):
        with pytest.raises(SystemExit):
            parse_ports(bad)
