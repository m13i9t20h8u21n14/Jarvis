"""Vision-mode voice phrases, camera stream reconnect, and quieter 'no GPS' logging."""
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from voice_engine import VISION_COMMANDS, build_nav_command_grammar


def test_vision_phrases_only_in_vision_mode():
    dest = str(PROJECT_ROOT / "destinations.json")
    nav, _ = build_nav_command_grammar(dest)
    vis, _ = build_nav_command_grammar(dest, include_vision=True)
    assert "what is in front of me" not in nav
    for phrase in VISION_COMMANDS:
        assert phrase in vis
    assert "take me to main gate" in vis or any(p.startswith("take me to") for p in vis)
    assert vis[-1] == "[unk]"


class _FakeCap:
    def __init__(self, frames_ok):
        self.frames_ok = frames_ok
        self.released = False

    def isOpened(self):
        return True

    def set(self, *_a):
        return True

    def read(self):
        import numpy as np
        if self.frames_ok:
            return True, np.zeros((480, 640, 3), dtype="uint8")
        return False, None

    def release(self):
        self.released = True


def test_camera_feed_reconnects_after_stream_loss(monkeypatch):
    import assistant

    opened = []

    def fake_capture(url):
        # 1st open: stream that dies; 2nd open: healthy stream
        cap = _FakeCap(frames_ok=len(opened) >= 1)
        opened.append(cap)
        return cap

    monkeypatch.setattr(assistant.cv2, "VideoCapture", fake_capture)
    feed = assistant.CameraFeed("http://phone:8080/video", reconnect_after_s=0.05)
    try:
        deadline = time.time() + 3.0
        ok = False
        while time.time() < deadline:
            ret, frame = feed.read(timeout=0.1)
            if ret and frame is not None:
                ok = True
                break
        assert ok, "camera never reconnected"
        assert len(opened) >= 2
        assert opened[0].released
    finally:
        feed.release()


def test_no_gps_message_printed_once_a_minute(monkeypatch, capsys):
    import gps_receiver

    monkeypatch.setattr(gps_receiver, "get_current_location", lambda **_k: None)
    monkeypatch.setattr(gps_receiver, "_MISSING_FIX_LOG", {"t": 0.0})
    clock = {"t": 1000.0}
    monkeypatch.setattr(gps_receiver.time, "time", lambda: clock["t"])
    for _ in range(10):  # 10 checks, 6 s apart = 54 s
        gps_receiver._explain_missing_fix("latest_gps.json", 10.0)
        clock["t"] += 6.0
    assert capsys.readouterr().out.count("no GPS fix received yet") == 1
