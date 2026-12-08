import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools import adb_gps_bridge


def test_parse_adb_devices_and_select():
    raw = (
        "List of devices attached\n"
        "ABC123\toffline\n"
        "YDZ9WCMJAASO65AE\tdevice\n"
        "EMU5554\tunauthorized\n"
    )
    parsed = adb_gps_bridge.parse_adb_devices(raw)
    assert parsed == [
        ("ABC123", "offline"),
        ("YDZ9WCMJAASO65AE", "device"),
        ("EMU5554", "unauthorized"),
    ]
    online = [s for s, st in parsed if st == "device"]
    assert adb_gps_bridge.select_target_device(online) == "YDZ9WCMJAASO65AE"
    assert adb_gps_bridge.select_target_device(online, requested_serial="MISSING") is None


def test_resolve_adb_path_prefers_explicit_and_rejects_missing(tmp_path):
    fake_adb = tmp_path / "adb.exe"
    fake_adb.write_text("stub", encoding="utf-8")
    assert adb_gps_bridge.resolve_adb_path(str(fake_adb)) == str(fake_adb.resolve())

    with pytest.raises(FileNotFoundError):
        adb_gps_bridge.resolve_adb_path(str(tmp_path / "does_not_exist.exe"))


def test_ensure_adb_reverse_invokes_expected_command():
    mock_res = mock.MagicMock(returncode=0, stdout="8081\n", stderr="")
    with mock.patch("tools.adb_gps_bridge.subprocess.run", return_value=mock_res) as run_mock:
        assert adb_gps_bridge.ensure_adb_reverse("C:/adb.exe", "SER1", port=8081) is True
    run_mock.assert_called_once_with(
        ["C:/adb.exe", "-s", "SER1", "reverse", "tcp:8081", "tcp:8081"],
        capture_output=True,
        text=True,
        timeout=5.0,
    )


def test_run_usb_bridge_reconnects_and_streams_fixes(tmp_path):
    gps_file = str(tmp_path / "latest_gps.json")
    reverse_calls = []

    # Cycle 1: disconnected, Cycle 2+: connected
    device_states = iter([[], ["DEV1"], ["DEV1"], ["DEV1"], ["DEV1"]])

    def fake_list(_adb):
        try:
            return next(device_states)
        except StopIteration:
            return ["DEV1"]

    def fake_reverse(_adb, serial, port=8081):
        reverse_calls.append((serial, port))
        return True

    def sender():
        time.sleep(0.35)
        base_t = time.time() - 2.0
        for i in range(2):
            ts_iso = datetime.fromtimestamp(base_t + i, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            payload = {
                "location": {
                    "timestamp": ts_iso,
                    "coords": {
                        "latitude": 13.3224522 + i * 0.0001,
                        "longitude": 77.1466293,
                        "accuracy": 4.2,
                        "speed": 0.1,
                        "heading": 90.0,
                    },
                }
            }
            req = urllib.request.Request(
                "http://127.0.0.1:8091",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3):
                pass
            time.sleep(0.15)

    with mock.patch("tools.adb_gps_bridge.resolve_adb_path", return_value="C:/adb.exe"), \
         mock.patch("tools.adb_gps_bridge.list_connected_devices", side_effect=fake_list), \
         mock.patch("tools.adb_gps_bridge.ensure_adb_reverse", side_effect=fake_reverse), \
         mock.patch("tools.adb_gps_bridge.check_phone_clock_skew", return_value=0.1) as skew_mock:
        t = threading.Thread(target=sender, daemon=True)
        t.start()
        captured = adb_gps_bridge.run_usb_bridge(
            port=8091,
            filename=gps_file,
            poll_interval=0.05,
            retry_interval=0.1,
            max_fixes=2,
            timeout_sec=5.0,
        )
        t.join(timeout=2)

    assert len(captured) == 2
    assert captured[0]["fix"]["lat"] == pytest.approx(13.3224522, abs=1e-6)
    assert ("DEV1", 8091) in reverse_calls
    skew_mock.assert_called_once()


def test_check_phone_clock_skew_warns_above_5s(capsys):
    now_t = time.time()

    with mock.patch("tools.adb_gps_bridge.time.time", side_effect=[now_t, now_t]), \
         mock.patch("tools.adb_gps_bridge.subprocess.run", return_value=mock.MagicMock(returncode=0, stdout=f"{int(now_t) + 1}\n", stderr="")):
        delta_ok = adb_gps_bridge.check_phone_clock_skew("C:/adb.exe", "SER1", max_skew_sec=5.0)
    out_ok = capsys.readouterr().out
    assert delta_ok is not None and abs(delta_ok) <= 5.0
    assert "Clock difference" in out_ok and "WARNING" not in out_ok

    with mock.patch("tools.adb_gps_bridge.time.time", side_effect=[now_t, now_t]), \
         mock.patch("tools.adb_gps_bridge.subprocess.run", return_value=mock.MagicMock(returncode=0, stdout=f"{int(now_t) + 14}\n", stderr="")):
        delta_bad = adb_gps_bridge.check_phone_clock_skew("C:/adb.exe", "SER1", max_skew_sec=5.0)
    out_bad = capsys.readouterr().out
    assert delta_bad is not None and delta_bad > 5.0
    assert "WARNING" in out_bad and "Clock difference" in out_bad
