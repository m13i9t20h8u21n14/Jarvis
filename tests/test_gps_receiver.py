import os
import sys
import time
import json
import subprocess
import shutil
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gps_receiver import (
    ensure_gps_receiver,
    get_best_recent_location,
    start_gps_server,
    get_current_location,
    save_latest_gps,
    sanitize_gps_file,
    parse_gps_payload,
    get_lan_ips,
    get_gpslogger_url,
    LocationResult,
    GPS_FILENAME
)
from route_optimizer import RouteOptimizer

TEST_FILE = "test_latest_gps.json"
TEST_PORT = 8089

def cleanup_test_files():
    for f in [TEST_FILE, GPS_FILENAME]:
        if os.path.exists(f):
            try:
                os.remove(f)
            except Exception:
                pass

def test_missing_file():
    print("\n--- Test 1: Missing GPS file ---")
    cleanup_test_files()
    loc = get_current_location(filename="non_existent_file.json")
    assert loc is None, "Missing file must return None"
    loc_default = get_current_location(filename=GPS_FILENAME)
    assert loc_default is None, "Missing default file must return None"
    print("[PASS] Missing file correctly returns None.")

def test_stale_fix():
    print("\n--- Test 2: Stale fix (> 10 s) by phone_time ---")
    cleanup_test_files()
    now_t = time.time()
    stale_timestamp = now_t - 15.0  # 15 seconds ago (> 10s)
    stale_iso = datetime.fromtimestamp(stale_timestamp, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    stale_data = {
        "lat": 13.3210,
        "lon": 77.1480,
        "accuracy": 4.5,
        "bearing": 120.0,
        "speed": 1.1,
        "phone_time": stale_iso,
        "received_at": now_t,  # Arrived just now, but fix itself is 15 s old!
        "timestamp": stale_timestamp
    }
    save_latest_gps(stale_data, filename=TEST_FILE)

    # get_current_location computes age from phone_time, NOT received_at
    loc = get_current_location(filename=TEST_FILE)
    assert loc is not None, "Stale fix must return a LocationResult"
    assert loc.lat == 13.3210
    assert loc.lon == 77.1480
    assert loc.age >= 14.0, f"Expected age >= 14.0s from phone_time, got {loc.age:.2f}s"
    print(f"  Fix age (from phone_time): {loc.age:.2f}s (> 10s confirmed even though received_at=now)")

    # When max_age=10 is requested, stale fix must return None
    loc_fresh_only = get_current_location(filename=TEST_FILE, max_age=10)
    assert loc_fresh_only is None, "max_age=10 must filter out 15s stale fix"

    # Tuple unpacking test
    fix_dict, age = loc
    assert isinstance(fix_dict, dict)
    assert age == loc.age
    print("[PASS] Stale fix (> 10s) verified: age correctly computed from fix timestamp.")

def test_curl_endpoints():
    print("\n--- Test 3: Live server testing with curl (GET & POST) ---")
    cleanup_test_files()
    server = start_gps_server(port=TEST_PORT, filename=TEST_FILE, print_urls=False)
    time.sleep(0.5)

    try:
        base_t = time.time() - 3.0
        t_iso = [
            datetime.fromtimestamp(base_t + i, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            for i in range(4)
        ]

        # A. Test curl GET with query parameters
        print("  -> Testing curl GET (GPSLogger query parameters)...")
        get_url = (
            f"http://127.0.0.1:{TEST_PORT}/?"
            f"lat=13.3215&lon=77.1485&acc=3.5&bearing=90.0&speed=1.2&time={t_iso[0]}"
        )
        res = subprocess.run(["curl", "-s", get_url], capture_output=True, text=True)
        assert res.returncode == 0, f"curl GET failed: {res.stderr}"
        resp_json = json.loads(res.stdout)
        assert resp_json.get("status") == "success", f"Server response not success: {resp_json}"

        loc = get_current_location(filename=TEST_FILE)
        assert loc is not None, "Fix must exist after GET"
        assert abs(loc.lat - 13.3215) < 1e-5
        assert abs(loc.lon - 77.1485) < 1e-5
        assert abs(loc.accuracy - 3.5) < 1e-5
        assert abs(loc.bearing - 90.0) < 1e-5
        assert abs(loc.speed - 1.2) < 1e-5
        assert loc.phone_time == t_iso[0]
        assert loc.age < 5.0, f"Expected fresh age < 5s, got {loc.age}"
        print(f"  [GET PASS] lat={loc.lat}, lon={loc.lon}, acc={loc.accuracy}m, bearing={loc.bearing}, speed={loc.speed}m/s, age={loc.age:.2f}s")

        # B. Test curl POST (JSON payload)
        print("  -> Testing curl POST (JSON payload)...")
        post_json = json.dumps({
            "lat": 13.3220,
            "lon": 77.1490,
            "acc": 4.0,
            "bearing": 180.0,
            "speed": 0.8,
            "time": t_iso[1]
        })
        res = subprocess.run(
            ["curl", "-s", "-X", "POST", "-H", "Content-Type: application/json", "-d", post_json, f"http://127.0.0.1:{TEST_PORT}/"],
            capture_output=True, text=True
        )
        assert res.returncode == 0, f"curl POST JSON failed: {res.stderr}"
        resp_json = json.loads(res.stdout)
        assert resp_json.get("status") == "success"

        loc = get_current_location(filename=TEST_FILE)
        assert loc is not None
        assert abs(loc.lat - 13.3220) < 1e-5
        assert abs(loc.lon - 77.1490) < 1e-5
        assert abs(loc.accuracy - 4.0) < 1e-5
        assert abs(loc.bearing - 180.0) < 1e-5
        assert abs(loc.speed - 0.8) < 1e-5
        assert loc.phone_time == t_iso[1]
        print(f"  [POST JSON PASS] lat={loc.lat}, lon={loc.lon}, acc={loc.accuracy}m, age={loc.age:.2f}s")

        # C. Test curl POST (form-urlencoded)
        print("  -> Testing curl POST (form-urlencoded payload)...")
        form_data = f"lat=13.3230&lon=77.1500&acc=2.1&bearing=270.0&speed=1.5&time={t_iso[2]}"
        res = subprocess.run(
            ["curl", "-s", "-X", "POST", "-d", form_data, f"http://127.0.0.1:{TEST_PORT}/"],
            capture_output=True, text=True
        )
        assert res.returncode == 0, f"curl POST form failed: {res.stderr}"
        resp_json = json.loads(res.stdout)
        assert resp_json.get("status") == "success"

        loc = get_current_location(filename=TEST_FILE)
        assert loc is not None
        assert abs(loc.lat - 13.3230) < 1e-5
        assert abs(loc.lon - 77.1500) < 1e-5
        assert abs(loc.accuracy - 2.1) < 1e-5
        assert abs(loc.bearing - 270.0) < 1e-5
        assert abs(loc.speed - 1.5) < 1e-5
        print(f"  [POST FORM PASS] lat={loc.lat}, lon={loc.lon}, acc={loc.accuracy}m, age={loc.age:.2f}s")

        # D. Test Traccar Client v9+ nested JSON payload
        print("  -> Testing curl POST (Traccar Client nested JSON payload)...")
        traccar_json = json.dumps({
            "device_id": "test-phone",
            "location": {
                "timestamp": t_iso[3],
                "coords": {
                    "latitude": 13.3240,
                    "longitude": 77.1510,
                    "accuracy": 3.2,
                    "speed": 1.1,
                    "heading": 45.0,
                },
            },
        })
        res = subprocess.run(
            ["curl", "-s", "-X", "POST", "-H", "Content-Type: application/json", "-d", traccar_json, f"http://127.0.0.1:{TEST_PORT}/"],
            capture_output=True, text=True
        )
        assert res.returncode == 0, f"curl POST Traccar JSON failed: {res.stderr}"
        resp_json = json.loads(res.stdout)
        assert resp_json.get("status") == "success"
        loc = get_current_location(filename=TEST_FILE)
        assert abs(loc.lat - 13.3240) < 1e-5
        assert abs(loc.lon - 77.1510) < 1e-5
        assert abs(loc.accuracy - 3.2) < 1e-5
        assert abs(loc.bearing - 45.0) < 1e-5
        assert abs(loc.speed - 1.1) < 1e-5

        # E. Test invalid payload returns 400
        print("  -> Testing invalid curl request (missing lon)...")
        res = subprocess.run(
            ["curl", "-s", f"http://127.0.0.1:{TEST_PORT}/?lat=13.3230"],
            capture_output=True, text=True
        )
        resp_json = json.loads(res.stdout)
        assert resp_json.get("status") == "error"
        print("  [INVALID PAYLOAD PASS] Correctly rejected with status: error.")

    finally:
        server.shutdown()
        cleanup_test_files()

def test_startup_helpers():
    print("\n--- Test 4: Startup IP & URL format helpers ---")
    lan_ips = get_lan_ips()
    assert len(lan_ips) > 0, "Must return at least one IP"
    for ip in lan_ips:
        url = get_gpslogger_url(ip, 8081)
        assert f"http://{ip}:8081/" in url
        assert "%LAT" in url and "%LON" in url and "%ACC" in url and "%DIR" in url and "%SPD" in url and "%TIME" in url
        print(f"  IP: {ip} -> URL: {url}")
    print("[PASS] Startup LAN IPs and GPSLogger URLs generated correctly.")


def test_future_dated_fix_rejected_and_cleared_on_startup():
    """
    A fix timestamped > 5 s in the future must be treated as invalid by gps_receiver
    and validate_gps_fix, and a corrupted future-dated file on disk must not block
    subsequent real fixes and is cleared on server startup.
    """
    import tempfile

    tmp_dir = tempfile.mkdtemp(prefix="gps_future_")
    try:
        future_file = os.path.join(tmp_dir, "latest_gps.json")
        now_t = time.time()
        future_ts = now_t + 120.0
        future_iso = datetime.fromtimestamp(future_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        future_pkt = parse_gps_payload({
            "location": {
                "timestamp": future_iso,
                "coords": {"latitude": 13.3215, "longitude": 77.1485, "accuracy": 4.0},
            }
        })

        # 1. save_latest_gps refuses to persist a >5 s future-dated fix
        assert save_latest_gps(future_pkt, filename=future_file) is False
        assert not os.path.exists(future_file)

        # 2. If a corrupted future-dated fix was left on disk externally, get_current_location
        #    and validate_gps_fix treat it as invalid instead of clamping age to 0.0
        with open(future_file, "w", encoding="utf-8") as f:
            json.dump(future_pkt, f)

        assert get_current_location(filename=future_file) is None

        ro = RouteOptimizer(osm_file=None)
        valid_bad, err_bad = ro.validate_gps_fix(LocationResult(future_pkt, age=-120.0))
        assert valid_bad is False and err_bad == "Waiting for location."
        valid_dict, _ = ro.validate_gps_fix(future_pkt)
        assert valid_dict is False

        # 3. Corrupted future-dated file does NOT block a valid current fix from saving
        valid_iso = datetime.fromtimestamp(now_t - 1.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        valid_pkt = parse_gps_payload({
            "location": {
                "timestamp": valid_iso,
                "coords": {"latitude": 13.3224522, "longitude": 77.1466293, "accuracy": 5.0},
            }
        })
        assert save_latest_gps(valid_pkt, filename=future_file) is True
        loc = get_current_location(filename=future_file)
        assert loc is not None and abs(loc.lat - 13.3224522) < 1e-6

        # 4. Also verify start_gps_server clears a leftover future-dated file on startup
        with open(future_file, "w", encoding="utf-8") as f:
            json.dump(future_pkt, f)
        srv = start_gps_server(port=TEST_PORT + 2, filename=future_file, print_urls=False)
        try:
            assert not os.path.exists(future_file)
        finally:
            srv.shutdown()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_ensure_gps_receiver_reuses_existing_port():
    """Calling ensure_gps_receiver twice on the same port detects the running listener instead of raising OSError."""
    tmp_file = "test_ensure_gps.json"
    if os.path.exists(tmp_file):
        os.remove(tmp_file)
    port = TEST_PORT + 3
    srv1, started1 = ensure_gps_receiver(port=port, filename=tmp_file, print_urls=False)
    assert started1 is True and srv1 is not None
    try:
        srv2, started2 = ensure_gps_receiver(port=port, filename=tmp_file, print_urls=False)
        assert started2 is False and srv2 is None
    finally:
        srv1.shutdown()
        if os.path.exists(tmp_file):
            os.remove(tmp_file)


def test_good_fix_not_overwritten_by_worse_fix():
    """A valid ~20m fix received within 5 s must not be overwritten by a >2x worse ~120m fix."""
    import tempfile

    tmp_dir = tempfile.mkdtemp(prefix="gps_quality_")
    try:
        q_file = os.path.join(tmp_dir, "latest_gps.json")
        now_t = time.time()
        good_pkt = parse_gps_payload({
            "location": {
                "timestamp": datetime.fromtimestamp(now_t - 0.5, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "coords": {"latitude": 13.3224522, "longitude": 77.1466293, "accuracy": 18.0},
            }
        })
        assert save_latest_gps(good_pkt, filename=q_file) is True

        # Worse (> 2x: 120m > 2*18m) arriving within 5s must be rejected on disk and in RouteOptimizer
        bad_pkt = parse_gps_payload({
            "location": {
                "timestamp": datetime.fromtimestamp(now_t, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "coords": {"latitude": 13.3250, "longitude": 77.1490, "accuracy": 120.0},
            }
        })
        assert save_latest_gps(bad_pkt, filename=q_file) is False

        stored = get_current_location(filename=q_file)
        assert stored is not None and abs(stored.accuracy - 18.0) < 1e-6
        best = get_best_recent_location(filename=q_file)
        assert best is not None and abs(best.accuracy - 18.0) < 1e-6

        ro = RouteOptimizer(osm_file=None)
        assert ro.validate_gps_fix(stored, for_start=False)[0] is True
        bad_loc = LocationResult(bad_pkt, age=0.5)
        assert ro.validate_gps_fix(bad_loc, for_start=False)[0] is False
        chosen = ro.select_best_recent_fix(bad_loc, for_start=False)
        assert abs(chosen.accuracy - 18.0) < 1e-6
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    print("=== RUNNING GPS RECEIVER TEST SUITE ===")
    test_missing_file()
    test_stale_fix()
    test_curl_endpoints()
    test_startup_helpers()
    test_future_dated_fix_rejected_and_cleared_on_startup()
    test_ensure_gps_receiver_reuses_existing_port()
    test_good_fix_not_overwritten_by_worse_fix()
    print("\n=== ALL GPS RECEIVER TESTS PASSED SUCCESSFULLY! ===")
