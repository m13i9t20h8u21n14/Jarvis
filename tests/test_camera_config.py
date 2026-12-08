import sys
import tempfile
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

from config_manager import load_config, get_camera_url, get_show_window
from assistant import parse_args, resolve_camera_url, resolve_show_window, connect_camera_with_retry


class FakeCapture:
    def __init__(self, opened):
        self._opened = opened
        self.released = False

    def isOpened(self):
        return self._opened

    def release(self):
        self.released = True


def test_camera_url_config_and_cli_override():
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert "camera_url" in cfg
    assert get_camera_url(cfg) == cfg["camera_url"]

    args_default = parse_args(["--show"])
    assert args_default.camera is None
    assert resolve_camera_url(args_default, cfg) == cfg["camera_url"]

    override = "http://192.168.1.50:8080/video"
    args_override = parse_args(["--camera", override])
    assert args_override.camera == override
    assert resolve_camera_url(args_override, cfg) == override


def test_camera_retry_succeeds_after_failures(capsys):
    clock = [0.0]
    sleeps = []
    attempts = []
    spoken = []

    def fake_monotonic():
        return clock[0]

    def fake_sleep(sec):
        sleeps.append(sec)
        clock[0] += sec

    def fake_factory(url, width=640, height=480):
        idx = len(attempts) + 1
        cap = FakeCapture(opened=(idx == 3))
        attempts.append((url, width, height, cap))
        return cap

    res = connect_camera_with_retry(
        "http://10.0.0.5:8080/video",
        max_wait_s=60.0,
        retry_interval_s=5.0,
        camera_factory=fake_factory,
        speak_fn=spoken.append,
        monotonic_fn=fake_monotonic,
        sleep_fn=fake_sleep,
    )

    assert res is not None and res.isOpened()
    assert len(attempts) == 3
    assert attempts[0][3].released and attempts[1][3].released
    assert not attempts[2][3].released
    assert sleeps == [5.0, 5.0]
    assert spoken == ["Camera not available. Retrying."]
    out = capsys.readouterr().out
    assert "http://10.0.0.5:8080/video" in out


def test_camera_retry_gives_up_after_60s(capsys):
    clock = [0.0]
    sleeps = []
    spoken = []
    captures = []

    def fake_monotonic():
        return clock[0]

    def fake_sleep(sec):
        sleeps.append(sec)
        clock[0] += sec

    def fake_factory(url, width=640, height=480):
        cap = FakeCapture(opened=False)
        captures.append(cap)
        return cap

    res = connect_camera_with_retry(
        "http://10.0.0.99:8080/video",
        max_wait_s=60.0,
        retry_interval_s=5.0,
        camera_factory=fake_factory,
        speak_fn=spoken.append,
        monotonic_fn=fake_monotonic,
        sleep_fn=fake_sleep,
    )

    assert res is None
    assert sum(sleeps) == 60.0
    assert all(s == 5.0 for s in sleeps)
    assert len(captures) == 13  # t=0s, 5s, 10s, ..., 60s
    assert all(c.released for c in captures)
    assert spoken == ["Camera not available. Retrying."]
    out = capsys.readouterr().out
    assert "http://10.0.0.99:8080/video" in out


def test_show_window_default_and_cli_overrides():
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert cfg.get("show_window") is True
    assert get_show_window(cfg) is True

    args_default = parse_args([])
    assert args_default.show is None
    assert resolve_show_window(args_default, cfg) is True

    args_headless = parse_args(["--no-show"])
    assert args_headless.show is False
    assert resolve_show_window(args_headless, cfg) is False

    args_show = parse_args(["--show"])
    assert args_show.show is True
    assert resolve_show_window(args_show, {"show_window": False}) is True
