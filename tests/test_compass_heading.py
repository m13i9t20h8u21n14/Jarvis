import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

from compass_heading import (
    HeadingProvider,
    circular_mean_deg,
    heading_from_ipwebcam_sensors,
    heading_from_termux_sensor,
    sensors_url_from_camera_url,
)


def test_sensors_url_and_circular_smoothing():
    assert sensors_url_from_camera_url("http://172.19.85.239:8080/video") == "http://172.19.85.239:8080/sensors.json"
    assert sensors_url_from_camera_url("0") is None

    # Circular wrap-around smoothing across 355 and 5 deg -> ~0 deg, high R
    mean_deg, r_bar = circular_mean_deg([355.0, 358.0, 2.0, 5.0])
    assert mean_deg < 5.0 or mean_deg > 355.0
    assert r_bar > 0.99

    # Chaotic angles -> low resultant R
    _m2, r_bad = circular_mean_deg([0.0, 90.0, 180.0, 270.0])
    assert r_bad < 0.2


def test_ipwebcam_and_termux_chest_mount_heading_and_fallbacks():
    # Chest-mounted upright phone facing East (90 deg):
    # - Device +Y (top) = World Up (0,0,1)
    # - Device +X (right edge of screen) = World South (0,-1,0)
    # - Device -Z (rear camera) = World East (1,0,0) => mag in dev coords: World North (0,1,0) is -X_dev -> mag=(-40, 0, 0), accel=(0, 9.8, 0)
    payload_mag_accel = {
        "accel": {"data": [[1000, [0.0, 9.81, 0.0]]]},
        "mag": {"data": [[1000, [-40.0, 0.0, 0.0]]]},
    }
    hdg, mag_norm, src = heading_from_ipwebcam_sensors(payload_mag_accel)
    assert src == "mag+accel"
    assert abs(hdg - 90.0) < 2.0, hdg
    assert abs(mag_norm - 40.0) < 0.1

    # Flat face-up phone rotated 90 deg clockwise (+Y pointing East, +Z pointing Up):
    # World North (0,1,0) lies along -X_dev => mag=(-40, 0, 0), accel=(0, 0, 9.81)
    payload_flat = {
        "accel": {"data": [[1000, [0.0, 0.0, 9.81]]]},
        "mag": {"data": [[1000, [-40.0, 0.0, 0.0]]]},
    }
    hdg_flat, _mn, _s = heading_from_ipwebcam_sensors(payload_flat)
    assert abs(hdg_flat - 90.0) < 2.0, hdg_flat

    # Rotation vector quaternion for flat -90 deg Z rotation (qz = -sin(45), qw = cos(45)) -> +Y points East (90 deg)
    s45 = math.sin(math.radians(45.0))
    c45 = math.cos(math.radians(45.0))
    payload_rot = {"rot_vector": {"data": [[1000, [0.0, 0.0, -s45, c45]]]}}
    hdg_rot, _m, src_rot = heading_from_ipwebcam_sensors(payload_rot)
    assert src_rot == "rot_vector"
    assert abs(hdg_rot - 90.0) < 2.0, hdg_rot

    # Termux:API JSON fallback
    termux_json = {
        "Accelerometer": {"values": [0.0, 9.81, 0.0]},
        "Magnetic Field": {"values": [-40.0, 0.0, 0.0]},
    }
    t_hdg, _tm, t_src = heading_from_termux_sensor(termux_json)
    assert t_src == "termux_mag+accel"
    assert abs(t_hdg - 90.0) < 2.0

    # Provider priority: IP Webcam -> Termux -> GPS (speed > 0.7 m/s ONLY)
    hp = HeadingProvider(camera_url="http://127.0.0.1:8080/video", adb_path="adb")
    with mock.patch.object(hp, "fetch_ipwebcam_once", side_effect=OSError("down")), \
         mock.patch.object(hp, "fetch_termux_once", return_value=(123.0, 45.0, "termux_rot")):
        assert hp.probe_startup_source() == "termux_sensor"
        info = hp.get_heading(gps_fix={"speed": 0.2, "bearing": 10.0})
        assert info["source"] == "termux_sensor"
        assert abs(info["heading"] - 123.0) < 1.0

    # No compass active -> GPS ignored when speed <= 0.7, accepted when speed > 0.7
    hp_gps = HeadingProvider(camera_url=None)
    assert hp_gps.get_heading(gps_fix={"speed": 0.65, "bearing": 200.0})["heading"] is None
    g_info = hp_gps.get_heading(gps_fix={"speed": 0.85, "bearing": 200.0})
    assert g_info["source"] == "gps" and abs(g_info["heading"] - 200.0) < 1e-6

    # Unstable compass triggers one-time "calibrate compass" hint
    hp_bad = HeadingProvider(camera_url=None)
    for t_i, ang in enumerate([0.0, 120.0, 240.0, 30.0]):
        hp_bad._record_compass_sample(ang, "ip_webcam", mag_norm=42.0, now_mono=10.0 + t_i * 0.1)
    assert hp_bad.get_heading(now_mono=10.5)["unstable"] is True
    hint = hp_bad.consume_unstable_hint()
    assert hint and "calibrate compass" in hint.lower()
    assert hp_bad.consume_unstable_hint() is None
