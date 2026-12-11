import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import assistant
from config_manager import get_campus_files, load_config
from gps_receiver import LocationResult
from route_optimizer import RouteOptimizer
from tools import preflight


def test_adb_and_reverse_check():
    ok_res = preflight.check_adb_and_reverse(
        resolve_adb_fn=lambda _p=None: "adb.exe",
        list_devices_fn=lambda _a: ["ZY22G51234"],
        run_cmd_fn=lambda *a, **k: subprocess.CompletedProcess(
            a[0], 0, stdout="UsbFfs tcp:8081 tcp:8081\n", stderr=""
        ),
        port_open_fn=lambda _port: True,
    )
    assert ok_res.passed is True
    assert "ZY22G51234" in ok_res.detail

    no_rev = preflight.check_adb_and_reverse(
        resolve_adb_fn=lambda _p=None: "adb.exe",
        list_devices_fn=lambda _a: ["ZY22G51234"],
        run_cmd_fn=lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="", stderr=""),
        port_open_fn=lambda _port: True,
    )
    assert no_rev.passed is False
    assert "adb_gps_bridge.py" in no_rev.fix_hint

    no_dev = preflight.check_adb_and_reverse(
        resolve_adb_fn=lambda _p=None: "adb.exe",
        list_devices_fn=lambda _a: [],
    )
    assert no_dev.passed is False
    assert "USB debugging" in no_dev.fix_hint


def test_gps_live_checks_cadence_speed_accuracy_and_clock_skew():
    seq = [
        LocationResult({"lat": 13.322, "lon": 77.146, "accuracy": 12.0, "speed": 0.4, "timestamp": "2026-12-11T10:00:00Z"}, 0.4),
        LocationResult({"lat": 13.322, "lon": 77.146, "accuracy": 11.5, "speed": 0.6, "timestamp": "2026-12-11T10:00:01Z"}, 0.3),
    ]
    idx = {"i": 0}
    mono = {"t": 100.0}

    def fake_read(filename=None, max_age=None):
        val = seq[min(idx["i"], len(seq) - 1)]
        idx["i"] += 1
        return val

    def fake_mono():
        mono["t"] += 0.5
        return mono["t"]

    ok = preflight.check_gps_live(
        sample_window_s=3.0,
        poll_interval_s=0.1,
        adb_path="adb.exe",
        device="DEV1",
        read_loc_fn=fake_read,
        skew_fn=lambda *_a, **_k: 0.4,
        mono_fn=fake_mono,
        sleep_fn=lambda _s: None,
    )
    assert ok.passed is True, ok
    assert "acc=11.5m" in ok.detail and "speed=0.60m/s" in ok.detail

    # Fail when speed is None, accuracy > 25m, and clock skew >= 5s
    bad_idx = {"i": 0}
    bad_mono = {"t": 200.0}
    bad_loc = LocationResult(
        {"lat": 13.322, "lon": 77.146, "accuracy": 40.0, "speed": None, "timestamp": "2026-12-11T10:00:02Z"},
        0.5,
    )

    def bad_read(filename=None, max_age=None):
        bad_idx["i"] += 1
        return LocationResult(
            {
                "lat": bad_loc.lat,
                "lon": bad_loc.lon,
                "accuracy": 40.0,
                "speed": None,
                "timestamp": f"2026-12-11T10:00:0{min(bad_idx['i'], 9)}Z",
            },
            0.5,
        )

    def bad_m():
        bad_mono["t"] += 0.6
        return bad_mono["t"]

    bad = preflight.check_gps_live(
        sample_window_s=1.2,
        poll_interval_s=0.2,
        adb_path="adb.exe",
        device="DEV1",
        read_loc_fn=bad_read,
        skew_fn=lambda *_a, **_k: -12.0,
        mono_fn=bad_m,
        sleep_fn=lambda _s: None,
    )
    assert bad.passed is False
    assert "clock skew" in bad.detail
    assert "speed is None" in bad.detail
    assert "accuracy 40.0 m" in bad.detail


def test_geofence_check_siddaganga_mutt_inside_and_outside():
    cfg = load_config()
    cf = get_campus_files("siddaganga_mutt", config_data=cfg)
    assert cf["key"] == "siddaganga_mutt"
    ro = RouteOptimizer(
        osm_file=cf["osm_file"],
        graph_json_file=cf["graph_file"],
        campus_name=cf["display_name"],
    )
    center = ro.destinations.get("DINING HALL") or next(iter(ro.destinations.values()))
    in_lat, in_lon = float(center["lat"]), float(center["lon"])
    inside_res = preflight.check_geofence(cf, fix_dict={"lat": in_lat, "lon": in_lon}, route_optimizer=ro)
    assert inside_res.passed is True
    assert "Siddaganga Mutt" in inside_res.detail

    outside_res = preflight.check_geofence(
        cf,
        fix_dict={"lat": in_lat + 0.005, "lon": in_lon + 0.005},
        route_optimizer=ro,
    )
    assert outside_res.passed is False
    assert "m outside Siddaganga Mutt" in outside_res.detail


def test_compass_and_camera_and_mic_vosk_and_tts_cache():
    # Compass wrap-around changing (358 -> 4 deg) -> PASS
    readings = [(358.0, 42.0, "rot_vector"), (4.0, 42.0, "rot_vector")]

    class FakeCompProvider:
        def __init__(self, vals):
            self.vals = list(vals)
            self.i = 0

        def fetch_ipwebcam_once(self):
            val = self.vals[min(self.i, len(self.vals) - 1)]
            self.i += 1
            return val

    comp_ok = preflight.check_compass(
        "http://127.0.0.1:8080/video",
        duration_s=1.0,
        min_delta_deg=2.0,
        provider=FakeCompProvider(readings),
        sleep_fn=lambda _s: None,
    )
    assert comp_ok.passed is True

    comp_stuck = preflight.check_compass(
        "http://127.0.0.1:8080/video",
        duration_s=0.3,
        min_delta_deg=2.0,
        provider=FakeCompProvider([(45.0, 42.0, "rot_vector"), (45.0, 42.0, "rot_vector")]),
        sleep_fn=lambda _s: None,
    )
    assert comp_stuck.passed is False
    assert "stuck" in comp_stuck.detail

    cam_ok = preflight.check_camera_stream(
        "http://127.0.0.1:8080/video",
        probe_fn=lambda _u, _t: (True, "http://127.0.0.1:8080/video reachable (HTTP 200)"),
    )
    assert cam_ok.passed is True

    import numpy as np

    black = np.zeros((120, 160, 3), dtype=np.uint8)
    cam_blocked = preflight.check_camera_stream(
        "http://127.0.0.1:8080/video",
        frames_probe_fn=lambda _u, _t: (200, [(1.0, black), (1.2, black)]),
    )
    assert cam_blocked.passed is False
    assert "BLOCKED" in cam_blocked.detail

    lit = np.full((120, 160, 3), 140, dtype=np.uint8)
    lit[20:80, 30:100] = (30, 180, 220)
    cam_frozen = preflight.check_camera_stream(
        "http://127.0.0.1:8080/video",
        frames_probe_fn=lambda _u, _t: (200, [(1.0, lit), (3.3, lit.copy())]),
    )
    assert cam_frozen.passed is False
    assert "FROZEN" in cam_frozen.detail

    # Mic (headset) + Vosk mock load
    cfg = load_config()
    cf = get_campus_files("siddaganga_mutt", config_data=cfg)
    mic_ok = preflight.check_mic_and_vosk(
        microphone_pref="auto",
        vosk_model_dir=cfg["vosk_model_dir"],
        destinations_path=cf["destinations_file"],
        campus_name=cf["display_name"],
        select_mic_fn=lambda **_k: ({"index": 3, "name": "JBL Tune Headset Hands-Free", "hostapi": "MME"}, False, []),
        valid_vosk_fn=lambda _d: True,
        load_vosk_fn=lambda _d, g: len(g),
    )
    assert mic_ok.passed is True
    assert "headset" in mic_ok.detail

    # Real Mutt Vosk model + grammar load check (if model dir exists in workspace)
    if os.path.isdir(cfg["vosk_model_dir"]):
        mic_real_vosk = preflight.check_mic_and_vosk(
            microphone_pref="auto",
            vosk_model_dir=cfg["vosk_model_dir"],
            destinations_path=cf["destinations_file"],
            campus_name=cf["display_name"],
            select_mic_fn=lambda **_k: ({"index": 3, "name": "JBL Tune Headset Hands-Free", "hostapi": "MME"}, False, []),
        )
        assert mic_real_vosk.passed is True, mic_real_vosk
        assert mic_real_vosk.meta["grammar_count"] > 10

    # Real Mutt TTS cache should be 100% complete
    tts_real = preflight.check_tts_cache(cf, cfg, cache_dir=assistant.TTS_CACHE_DIR)
    assert tts_real.passed is True, tts_real

    with tempfile.TemporaryDirectory() as tmpdir:
        tts_miss = preflight.check_tts_cache(cf, cfg, cache_dir=tmpdir)
        assert tts_miss.passed is False
        assert "missing" in tts_miss.detail

    # Report READY vs NOT READY formatting
    report_ok = preflight.format_preflight_report(
        True,
        [comp_ok, cam_ok, mic_ok, tts_real],
        cf,
    )
    assert report_ok.splitlines()[-1] == "READY"

    report_bad = preflight.format_preflight_report(
        False,
        [comp_stuck, cam_ok],
        cf,
    )
    assert "NOT READY - Things to fix:" in report_bad
    assert "1. Compass (/sensors.json):" in report_bad


def test_run_preflight_end_to_end_ready_and_not_ready(capsys):
    args = preflight.parse_args(["--campus", "siddaganga_mutt"])
    ok_runners = {
        "adb": lambda **_k: preflight.CheckResult("ADB & Reverse", True, "ok", meta={"adb_path": "adb.exe", "serial": "D1"}),
        "gps": lambda **_k: preflight.CheckResult("Live GPS & Clock", True, "ok", meta={"fix": {"lat": 13.322, "lon": 77.146}}),
        "geofence": lambda *_a, **_k: preflight.CheckResult("Campus Geofence", True, "Inside Siddaganga Mutt"),
        "compass": lambda *_a, **_k: preflight.CheckResult("Compass (/sensors.json)", True, "changing"),
        "camera": lambda *_a, **_k: preflight.CheckResult("Camera Stream", True, "HTTP 200"),
        "mic_vosk": lambda **_k: preflight.CheckResult("Microphone & Vosk", True, "headset + Vosk loaded"),
        "tts_cache": lambda *_a, **_k: preflight.CheckResult("TTS Cache", True, "1483/1483"),
    }
    all_ok, results, cf = preflight.run_preflight(args, runners=ok_runners)
    assert all_ok is True and len(results) == 7 and cf["key"] == "siddaganga_mutt"
    txt_ok = preflight.format_preflight_report(all_ok, results, cf)
    assert txt_ok.splitlines()[-1] == "READY"

    with mock.patch.object(preflight, "run_preflight", return_value=(False, [
        preflight.CheckResult("ADB & Reverse", False, "disconnected", fix_hint="Plug in USB"),
        preflight.CheckResult("TTS Cache", True, "complete"),
    ], cf)):
        rc = preflight.main(["--campus", "siddaganga_mutt"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "[FAIL] ADB & Reverse" in out and "Plug in USB" in out
    assert "NOT READY - Things to fix:" in out
