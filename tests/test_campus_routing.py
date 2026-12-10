import math
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "Vision"))

from config_manager import load_config, save_config, get_step_length, set_step_length
from gps_receiver import LocationResult
from route_optimizer import RouteOptimizer, compute_calibrated_step_length
from perception.distance_engine import DistanceEngine


def offset_lat_lon(lat, lon, north_m=0.0, east_m=0.0):
    """Return (lat, lon) shifted by north_m and east_m meters."""
    d_lat = north_m / 111320.0
    d_lon = east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + d_lat, lon + d_lon


def make_fix(lat, lon, age=0.5, accuracy=5.0, seq=1):
    return LocationResult(
        {
            "lat": lat,
            "lon": lon,
            "accuracy": accuracy,
            "bearing": 0.0,
            "speed": 1.0,
            "phone_time": f"2026-11-25T18:00:{seq:02d}",
            "received_at": 1000.0 + seq,
        },
        age,
    )


def test_graph_buildings_and_main_gate_routes():
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    stats = ro.graph_stats
    print("\n--- Walk Graph Stats (clipped +5m, no primary) ---")
    print(stats)
    assert stats["main_nodes"] == 33 and stats["main_edges"] == 69
    assert stats["main_components"] == 1
    assert "SHIVAKUMAR SWAMIJI GADDUGE" in ro.missing_entrance_buildings
    assert len(ro.destinations) == 12

    print("\n--- Boundary Exit Edges (clipped campus <-> outside +5m) ---")
    for ex in ro.boundary_exit_edges:
        print(
            f"  way={ex['osmid']} hw={ex['highway']} | "
            f"inside={ex['inside_node']} ({ex['inside_tags']}) <-> "
            f"outside={ex['outside_node']} ({ex['outside_tags']})"
        )

    # Penalty verification (primary >= 3x retained in get_road_penalty helper; excluded from campus graph)
    assert ro.get_road_penalty(highway="primary") >= 3.0
    assert ro.get_road_penalty(highway="unclassified") == 1.5
    for low_hw in ("service", "residential", "footway", "path", "steps"):
        assert ro.get_road_penalty(highway=low_hw) == 1.0

    # Verify every node in the routing graph lies inside campus polygon +5m
    from shapely.geometry import Point
    for nid, ndata in ro.graph.nodes(data=True):
        mx, my = ro._to_metric_crs.transform(ndata["x"], ndata["y"])
        assert ro.clip_poly_proj.contains(Point(mx, my)), f"Node {nid} outside +5m clip polygon!"

    # Route from Main Gate to every named building inside Siddaganga Mutt
    mg_lat, mg_lon = ro.main_gate
    print(f"\n--- Routes from Main Gate ({mg_lat:.6f}, {mg_lon:.6f}) to all {len(ro.destinations)} buildings ---")
    for b_name in ro.destinations:
        details = ro.calculate_route_details(mg_lat, mg_lon, b_name, step_length=0.75)
        assert details is not None, f"Failed routing to {b_name}"
        assert len(details["instructions"]) >= 1
        outside_m = sum(s["length_m"] for s in details["segments"] if s["highway"] == "primary")
        assert outside_m == 0.0, f"Route to {b_name} walked {outside_m}m on primary!"
        roads_summary = [f"{s['name']} ({s['highway']}, x{s['penalty']:.1f})" for s in details["segments"]]
        print(
            f"  -> {b_name} [entrance={details['has_entrance']}]: "
            f"road={details['road_distance_m']:.1f}m, last_leg={details['last_leg_m']:.1f}m, "
            f"outside_m=0.0m | roads={roads_summary} | final='{details['last_leg_instruction']}'"
        )


def test_geofence_outside_and_inside():
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))

    # Outside boundary (e.g. Tumkur Railway Station / well outside campus)
    out_loc = make_fix(13.3323, 77.1084, age=1.0, accuracy=5.0, seq=1)
    res_out = ro.start_campus_navigation(out_loc, "Dining Hall")
    assert isinstance(res_out, str) and res_out.startswith("You are about ") and res_out.endswith("metres outside Siddaganga Mutt.")
    assert not ro.nav_active

    # Inside shrunk (-10m) boundary (e.g., center of campus near Dining Hall / Atrium)
    in_loc = make_fix(13.3212, 77.1482, age=1.0, accuracy=5.0, seq=2)
    assert ro.is_inside_start_geofence(13.3212, 77.1482)
    for b_name in ro.destinations:
        ro.stop_navigation()
        res_in = ro.start_campus_navigation(in_loc, b_name)
        assert isinstance(res_in, list) and len(res_in) >= 1, f"Expected route for {b_name}, got {res_in}"
        assert ro.nav_active


def test_gate_jitter_no_flapping():
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    # Pick a point right inside the -10m start boundary near the north edge and jitter +-8m N/S
    in_loc = make_fix(13.3212, 77.1482, age=1.0, accuracy=5.0, seq=1)
    res = ro.start_campus_navigation(in_loc, "Dining Hall")
    assert isinstance(res, list) and ro.nav_active

    # Move near the boundary edge (within -10m to +15m hysteresis band) and jitter +-8m
    # Find nearest boundary vertex/segment around Main Gate area, stay within +12m of boundary
    mg_lat, mg_lon = ro.main_gate
    for seq_idx, delta_n in enumerate([0.0, 8.0, -8.0, 7.5, -7.5, 8.0, -8.0], start=2):
        j_lat, j_lon = offset_lat_lon(mg_lat, mg_lon, north_m=delta_n, east_m=0.0)
        msg = ro.check_navigation_geofence(make_fix(j_lat, j_lon, age=1.0, accuracy=5.0, seq=seq_idx))
        assert msg is None, f"Unexpected stop during +-8m gate jitter at delta_n={delta_n}: {msg}"
        assert ro.nav_active


def test_walking_out_mid_route_stops_after_3_fixes():
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    in_loc = make_fix(13.3212, 77.1482, age=1.0, accuracy=5.0, seq=1)
    res = ro.start_campus_navigation(in_loc, "Library")
    assert isinstance(res, list) and ro.nav_active

    # Far outside (> 15m outside boundary)
    out_lat, out_lon = 13.3250, 77.1460
    assert ro.is_outside_stop_geofence(out_lat, out_lon)

    # 2 consecutive fixes outside -> still active, then back inside resets streak
    assert ro.check_navigation_geofence(make_fix(out_lat, out_lon, seq=2)) is None
    assert ro.outside_streak == 1 and ro.nav_active
    assert ro.check_navigation_geofence(make_fix(out_lat, out_lon, seq=3)) is None
    assert ro.outside_streak == 2 and ro.nav_active
    assert ro.check_navigation_geofence(make_fix(13.3212, 77.1482, seq=4)) is None
    assert ro.outside_streak == 0 and ro.nav_active

    # Now 3 consecutive fixes outside -> stops on 3rd fix
    assert ro.check_navigation_geofence(make_fix(out_lat, out_lon, seq=5)) is None
    assert ro.check_navigation_geofence(make_fix(out_lat, out_lon, seq=6)) is None
    stop_msg = ro.check_navigation_geofence(make_fix(out_lat, out_lon, seq=7))
    assert stop_msg == "You have left Siddaganga Mutt. Navigation stopped."
    assert not ro.nav_active


def test_stale_and_inaccurate_fixes():
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    # Missing fix
    assert ro.start_campus_navigation(None, "Dining Hall") == "Waiting for location."
    # Stale fix (> 10 s)
    stale = make_fix(13.3212, 77.1482, age=11.0, accuracy=5.0, seq=1)
    assert ro.start_campus_navigation(stale, "Dining Hall") == "Waiting for location."
    # Poor accuracy: > 30 m rejected to start a route; 30 m accepted to start; > 25 m rejected for turn cues
    ro_acc = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    bad_start = make_fix(13.3212, 77.1482, age=1.0, accuracy=35.0, seq=2)
    assert ro_acc.start_campus_navigation(bad_start, "Dining Hall") == "Waiting for location."
    ok_start = make_fix(13.3212, 77.1482, age=1.0, accuracy=29.0, seq=3)
    assert ro_acc.validate_gps_fix(ok_start, for_start=True)[0] is True
    assert ro_acc.validate_gps_fix(ok_start, for_start=False)[0] is False


def test_stride_calibration_and_config_persistence():
    start_lat, start_lon = 13.3212, 77.1482
    end_lat, end_lon = offset_lat_lon(start_lat, start_lon, north_m=15.0, east_m=0.0)
    step_len = compute_calibrated_step_length(start_lat, start_lon, end_lat, end_lon, num_steps=20)
    assert step_len is not None and abs(step_len - 0.75) < 0.01

    # Invalid distances (< 0.5 m/step or > 1.0 m/step) must fail
    short_lat, short_lon = offset_lat_lon(start_lat, start_lon, north_m=5.0)
    assert compute_calibrated_step_length(start_lat, start_lon, short_lat, short_lon, 20) is None
    long_lat, long_lon = offset_lat_lon(start_lat, start_lon, north_m=25.0)
    assert compute_calibrated_step_length(start_lat, start_lon, long_lat, long_lon, 20) is None

    # Save into temp config and verify DistanceEngine & route step counts use it
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_cfg = tf.name
    try:
        orig = load_config()
        save_config(orig, path=tmp_cfg)
        set_step_length(0.75, path=tmp_cfg)
        assert get_step_length(path=tmp_cfg) == 0.75

        set_step_length(0.90, path=tmp_cfg)
        assert get_step_length(path=tmp_cfg) == 0.90

        cfg_90 = load_config(path=tmp_cfg)
        de = DistanceEngine(cfg_90)
        assert abs(de.step_length - 0.90) < 1e-6
        assert de.meters_to_steps(9.0) == 10
    finally:
        if os.path.exists(tmp_cfg):
            os.remove(tmp_cfg)


if __name__ == "__main__":
    test_graph_buildings_and_main_gate_routes()
    test_geofence_outside_and_inside()
    test_gate_jitter_no_flapping()
    test_walking_out_mid_route_stops_after_3_fixes()
    test_stale_and_inaccurate_fixes()
    test_stride_calibration_and_config_persistence()
    print("\nALL CAMPUS ROUTING TESTS PASSED!")
