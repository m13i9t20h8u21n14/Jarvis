import json
import os
from pathlib import Path
import queue
import shutil
import sys
import tempfile
import time
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
from config_manager import get_active_campus, get_campus_files, load_config, resolve_campus_name
from route_optimizer import RouteOptimizer
from tools.mark_place import (
    collect_averaged_entrance,
    list_places,
    remove_place,
    save_marked_place,
)
from tools.record_path import simplify_track_rdp, stitch_path_into_graph
from tools.simulate_walk import offset_lat_lon
from turn_by_turn_core import TurnByTurnNavigator, load_destinations, quantize_nav_steps
from voice_engine import build_nav_command_grammar


def _make_fix(lat, lon, t_sec=0.0, acc=8.0, speed=1.2, bearing=90.0):
    return (
        {
            "lat": float(lat),
            "lon": float(lon),
            "accuracy": float(acc),
            "speed": float(speed),
            "bearing": float(bearing),
            "phone_time": f"2026-12-10T12:{int(t_sec // 60):02d}:{t_sec % 60:05.2f}Z",
            "received_at": float(t_sec),
        },
        0.5,
    )


def _drain_tts_queue():
    items = []
    while True:
        try:
            items.append(assistant.tts_queue.get_nowait())
        except queue.Empty:
            break
    return items


def test_campus_config_switch_and_files():
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert get_active_campus(cfg) == "siddaganga_mutt"

    mutt = get_campus_files("siddaganga_mutt", base_dir=str(PROJECT_ROOT))
    college = get_campus_files("college", base_dir=str(PROJECT_ROOT))
    assert os.path.basename(mutt["osm_file"]) == "siddaganga.osm"
    assert os.path.basename(mutt["destinations_file"]) == "destinations.json"
    assert os.path.basename(mutt["graph_file"]) == "campus_graph.json"

    assert os.path.basename(college["osm_file"]) == "college.osm"
    assert os.path.basename(college["destinations_file"]) == "college_destinations.json"
    assert os.path.basename(college["graph_file"]) == "college_graph.json"
    assert resolve_campus_name("SIT") == "college"

    args = assistant.parse_args(["--campus", "college", "--nav-only"])
    resolved = assistant.resolve_active_campus(args, cfg)
    assert resolved["key"] == "college"
    assert os.path.exists(resolved["osm_file"])
    assert os.path.exists(resolved["destinations_file"])
    assert os.path.exists(resolved["graph_file"])


def test_college_graph_destinations_geofence_and_routing(tmp_path):
    ro = RouteOptimizer(
        osm_file=str(PROJECT_ROOT / "college.osm"),
        graph_json_file=str(PROJECT_ROOT / "college_graph.json"),
    )
    assert ro.graph_stats["main_nodes"] >= 40
    assert ro.graph_stats["main_edges"] >= 100
    assert "Siddaganga Institute of Technology" in ro.campus_display_name

    dests = load_destinations(str(PROJECT_ROOT / "college_destinations.json"), route_optimizer=ro)
    spoken_names = {d["spoken_name"] for d in dests}
    for required in (
        "KC Library",
        "Computer Science Building",
        "College Canteen",
        "Administration Block",
        "Golden Jubilee Building",
        "Stadium",
        "Health Centre",
    ):
        assert required in spoken_names, f"Missing {required} in {spoken_names}"

    # Inside campus vs outside campus geofence check
    kc = next(d for d in dests if d["spoken_name"] == "KC Library")
    assert ro.is_inside_start_geofence(kc["lat"], kc["lon"])
    out_lat, out_lon = offset_lat_lon(13.3265, 77.1255, north_m=1200.0, east_m=0.0)
    assert not ro.is_inside_start_geofence(out_lat, out_lon)
    out_msg = ro.format_outside_geofence_message(out_lat, out_lon)
    assert "outside Siddaganga Institute of Technology" in out_msg

    # Voice command grammar & TTS vocab cover college places
    grammar, prompt = build_nav_command_grammar(
        str(PROJECT_ROOT / "college_destinations.json"),
        campus_name="Siddaganga Institute of Technology",
    )
    assert "take me to kc library" in grammar
    assert "take me to college canteen" in grammar
    assert "Siddaganga Institute of Technology" in prompt

    # Route between two college places (KC Library -> Computer Science Building)
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "college_destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )
    handled, msgs = nav.handle_command(
        "take me to computer science building",
        loc=_make_fix(kc["lat"], kc["lon"], t_sec=1.0),
        now=1.0,
    )
    assert handled and nav.active
    assert msgs[0].startswith("Computer Science Building.") and msgs[0].endswith("Starting.")
    assert nav.total_road_m > 20.0
    nav.stop()


def test_recalc_cooldown_and_3_in_60s_giveup(tmp_path):
    """Recalculation safety: 10 s cooldown, and give up after 3 recalculations in 60 s.

    Since the 12 Dec fix a recalculated route starts from the user's real position (walk-to-path
    leg), so a user who STAYS where Jarvis recalculated is on the new route. To exercise the
    safety limits the simulated user keeps wandering to new spots that are off the current route.
    """
    import math

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "college.osm"))
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "college_destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )
    lib_lat, lib_lon = ro.destinations["KC Library"]["lat"], ro.destinations["KC Library"]["lon"]
    nav.handle_command("take me to computer science building", loc=_make_fix(lib_lat, lib_lon, 0.0), now=0.0)
    assert nav.active

    # Stadium center: inside the campus geofence and > 20 m from any mapped path
    stadium = ro.landmarks["Sri Shivakumara Swamiji Stadium"]
    s_lat, s_lon = stadium["lat"], stadium["lon"]
    assert ro.is_inside_start_geofence(s_lat, s_lon)
    assert ro._snap_to_nearest_edge(s_lat, s_lon)["dist_m"] > 20.0

    candidates = [(s_lat, s_lon)]
    for k in range(8):
        ang = math.radians(45 * k)
        for r_m in (35.0, 60.0):
            lat = s_lat + (r_m * math.cos(ang)) / 111320.0
            lon = s_lon + (r_m * math.sin(ang)) / (111320.0 * math.cos(math.radians(s_lat)))
            if ro.is_inside_start_geofence(lat, lon):
                candidates.append((lat, lon))

    def off_route_spot():
        for lat, lon in candidates:
            if nav.route_line_proj.project(lat, lon)[0] > nav.OFF_ROUTE_DIST_M + 5.0:
                return lat, lon
        raise AssertionError("no off-route test spot found")

    def recalc_kinds(evs):
        return [et for et, _, _ in evs if et == "recalculating"]

    # First 3 off-route fixes -> Recalculating #1 at t=3.0
    p = off_route_spot()
    for t in (1.0, 2.0):
        assert nav.update(_make_fix(*p, t), now=t) == []
    assert nav.update(_make_fix(*p, 3.0), now=3.0) == [("recalculating", "Recalculating.", True)]

    # NEW: standing still where we recalculated is ON the new route -> no more recalculations
    for t in range(4, 13):
        assert not recalc_kinds(nav.update(_make_fix(*p, float(t)), now=float(t))), t

    # Wander off the new route: cooldown has passed (t >= 13) -> Recalculating #2 after 3 fixes
    p = off_route_spot()
    assert not recalc_kinds(nav.update(_make_fix(*p, 13.0), now=13.0))
    assert not recalc_kinds(nav.update(_make_fix(*p, 14.0), now=14.0))
    assert recalc_kinds(nav.update(_make_fix(*p, 15.0), now=15.0)) == ["recalculating"]

    # Wander again IMMEDIATELY: still inside the 10 s cooldown -> ZERO recalculations until t=25
    p = off_route_spot()
    for t in range(16, 25):
        assert not recalc_kinds(nav.update(_make_fix(*p, float(t)), now=float(t))), t
    assert nav.update(_make_fix(*p, 25.0), now=25.0) == []
    assert nav.update(_make_fix(*p, 26.0), now=26.0) == []
    assert recalc_kinds(nav.update(_make_fix(*p, 27.0), now=27.0)) == ["recalculating"]

    # 3 recalculations within 60 s -> the next trigger gives up cleanly
    p = off_route_spot()
    for t in range(28, 37):
        nav.update(_make_fix(*p, float(t)), now=float(t))
    assert nav.update(_make_fix(*p, 37.0), now=37.0) == []
    assert nav.update(_make_fix(*p, 38.0), now=38.0) == []
    giveup = nav.update(_make_fix(*p, 39.0), now=39.0)
    assert giveup == [("instruction", nav.NO_PATH_MSG, False)]
    assert not nav.active


def test_start_orientation_keep_turning_and_tts_bugs(tmp_path):
    # 1. Start orientation: "Turn left." ONCE, then "Keep turning left." at most every 4 s, then align beep
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "college.osm"))
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "college_destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )
    lib_lat, lib_lon = ro.destinations["KC Library"]["lat"], ro.destinations["KC Library"]["lon"]
    details = ro.calculate_route_details(lib_lat, lib_lon, "Computer Science Building")
    road_lat, road_lon = details["polyline_coords"][0]
    seg0_brg = details["segments"][0]["entry_bearing"]
    # User is rotated +90 deg right of street, so needs to turn left (-90)
    wrong_hdg = (seg0_brg + 90.0) % 360.0

    handled, start_msgs = nav.handle_command(
        "take me to computer science building",
        loc=_make_fix(road_lat, road_lon, 0.0),
        now=0.0,
        heading=wrong_hdg,
    )
    assert handled and start_msgs[1] == "Turn left."

    cues = []
    for sec in range(1, 13):
        evs = nav.update(_make_fix(road_lat, road_lon, float(sec)), now=float(sec), heading=wrong_hdg)
        cues.extend((sec, txt) for _et, txt, _an in evs if txt)

    # Never repeats "Turn left." again; emits "Keep turning left." at most every 4 s (t=4, 8, 12)
    assert all(txt != "Turn left." for _s, txt in cues), cues
    keep_times = [s for s, txt in cues if txt == "Keep turning left."]
    assert len(keep_times) == 3 and all((b - a) >= 4 for a, b in zip(keep_times, keep_times[1:])), keep_times

    aligned_evs = nav.update(_make_fix(road_lat, road_lon, 13.0), now=13.0, heading=seg0_brg)
    assert any(et == "align_beep" for et, _, _ in aligned_evs)
    assert any(txt.startswith("Walk straight,") for _, txt, _ in aligned_evs)
    nav.stop()

    # 2. Step counts > 500 quantize by 100s and exist in vocabulary
    assert quantize_nav_steps(640) == 600
    assert quantize_nav_steps(760) == 800
    nav_v = set(assistant.build_nav_vocabulary(str(PROJECT_ROOT / "college_destinations.json"), str(PROJECT_ROOT / "college_graph.json")))
    assert "600 steps." in nav_v
    assert "800 steps." in nav_v
    assert "Keep turning left." in nav_v
    assert "Keep turning right." in nav_v

    # 3. TTS queue deduplicates non-hazard phrases & drops PRIORITY_NAV > 3.0 s
    _drain_tts_queue()
    assert assistant._enqueue_tts("Keep turning left.", allow_network=False, priority=assistant.PRIORITY_NAV) is True
    assert assistant._enqueue_tts("Keep turning left.", allow_network=False, priority=assistant.PRIORITY_NAV) is False
    items = _drain_tts_queue()
    assert len(items) == 1

    assistant.quit_flag = False
    played = []
    fake_offline = mock.MagicMock()
    fake_offline.getProperty.return_value = []
    fake_pyttsx3 = mock.MagicMock()
    fake_pyttsx3.init.return_value = fake_offline
    fake_offline.say.side_effect = lambda _t: setattr(assistant, "quit_flag", True)

    old_nav_ts = time.perf_counter() - 3.5
    assistant._enqueue_tts("Recalculating.", allow_network=False, priority=assistant.PRIORITY_NAV, enqueued_at=old_nav_ts)
    assistant._enqueue_tts("sentinel_stop_test", allow_network=False, priority=assistant.PRIORITY_SYSTEM, enqueued_at=time.perf_counter())
    with mock.patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}), \
         mock.patch.object(assistant.pygame.mixer.music, "load", side_effect=lambda p: played.append(p)):
        try:
            assistant.tts_loop()
        finally:
            assistant.quit_flag = False
    assert played == []


def test_mark_place_and_record_path_college_tools(tmp_path):
    # Copy college JSONs to tmp_path so test never mutates repo files
    dest_copy = tmp_path / "college_destinations.json"
    graph_copy = tmp_path / "college_graph.json"
    shutil.copyfile(PROJECT_ROOT / "college_destinations.json", dest_copy)
    shutil.copyfile(PROJECT_ROOT / "college_graph.json", graph_copy)

    # 1. mark_place averages fixes < 15 m and rejects fixes >= 15 m
    clock = [0.0]
    fixes = [
        ({"lat": 13.327000, "lon": 77.125000, "accuracy": 25.0, "phone_time": "1"}, 0.5),  # rejected (>=15m)
        ({"lat": 13.327100, "lon": 77.125100, "accuracy": 6.0, "phone_time": "2"}, 0.5),
        ({"lat": 13.327300, "lon": 77.125300, "accuracy": 8.0, "phone_time": "3"}, 0.5),
    ]
    idx = [0]

    def fake_poll():
        item = fixes[min(idx[0], len(fixes) - 1)]
        idx[0] += 1
        return item

    def fake_sleep(sec):
        clock[0] += sec

    avg = collect_averaged_entrance(
        duration_s=1.0,
        max_accuracy_m=15.0,
        poll_fn=fake_poll,
        monotonic_fn=lambda: clock[0],
        sleep_fn=fake_sleep,
    )
    assert avg["sample_count"] == 2
    assert abs(avg["lat"] - 13.3272) < 1e-6 and abs(avg["lon"] - 77.1252) < 1e-6

    action, saved = save_marked_place(str(dest_copy), "Robotics Lab", "robotics, ai lab", avg["lat"], avg["lon"])
    assert action == "added" and saved["has_entrance"] is True
    assert any(p["spoken_name"] == "Robotics Lab" for p in list_places(str(dest_copy)))
    assert remove_place(str(dest_copy), "Robotics Lab") is not None
    assert not any(p["spoken_name"] == "Robotics Lab" for p in list_places(str(dest_copy)))

    # 2. record_path simplifies track and connects to nearest existing paths in college_graph.json
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "college.osm"))
    n0 = next(iter(ro.graph.nodes(data=True)))
    start_lat, start_lon = float(n0[1]["y"]), float(n0[1]["x"])
    p1_lat, p1_lon = offset_lat_lon(start_lat, start_lon, north_m=15.0, east_m=0.0)
    p2_lat, p2_lon = offset_lat_lon(start_lat, start_lon, north_m=30.0, east_m=0.2)  # nearly collinear (< 2.5m)
    p3_lat, p3_lon = offset_lat_lon(start_lat, start_lon, north_m=45.0, east_m=20.0)

    simp = simplify_track_rdp([(start_lat, start_lon), (p1_lat, p1_lon), (p2_lat, p2_lon), (p3_lat, p3_lon)], tolerance_m=2.5)
    assert len(simp) == 3  # middle nearly-collinear points simplified to bend + endpoints

    before_edges = len(json.loads(graph_copy.read_text(encoding="utf-8"))["edges"])
    res = stitch_path_into_graph(
        str(graph_copy),
        [(start_lat, start_lon), (p1_lat, p1_lon), (p2_lat, p2_lon), (p3_lat, p3_lon)],
        name="Test Footpath",
    )
    after_edges = len(json.loads(graph_copy.read_text(encoding="utf-8"))["edges"])
    assert after_edges > before_edges and res["length_m"] > 40.0

    # Merged custom edges load cleanly in RouteOptimizer
    ro_custom = RouteOptimizer(osm_file=str(PROJECT_ROOT / "college.osm"), graph_json_file=str(graph_copy))
    assert ro_custom.graph_stats.get("custom_edges", 0) >= 2
