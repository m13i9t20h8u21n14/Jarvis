"""Teach-and-repeat recorded routes.

A helper walks Main Gate -> Rice Mill once (noisy GPS, glitches, weak fixes). Jarvis then
guides the user along that exact walked path, in both directions, rejoins it after a drift,
and falls back to the map when the user is not near any recorded route.
"""

import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pytest  # noqa: E402

from recorded_routes import (  # noqa: E402
    JOIN_RADIUS_M,
    RecordedRoute,
    RecordedRouteStore,
    build_route_details,
    clean_track,
    haversine_m,
    route_filename,
    save_recorded_route,
)
from turn_by_turn_core import TurnByTurnNavigator, build_turn_events_from_segments  # noqa: E402

MAIN_GATE = (13.322452, 77.146629)
RICE_MILL = (13.320214, 77.147334)
CORNER = (RICE_MILL[0], MAIN_GATE[1])  # walk south from the gate, then east to the rice mill


def offset(lat, lon, north_m=0.0, east_m=0.0):
    return (
        lat + north_m / 111320.0,
        lon + east_m / (111320.0 * math.cos(math.radians(lat))),
    )


def walk_points(path, spacing_m=1.3):
    """Evenly spaced points along polyline path."""
    pts = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        d = haversine_m(a[0], a[1], b[0], b[1])
        n = max(1, int(d / spacing_m))
        for i in range(1, n + 1):
            f = i / n
            pts.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
    return pts


def helper_recording(seed=1):
    """Raw fixes as recorded by tools/record_route.py: noise, 2 glitch jumps, a few weak fixes."""
    rng = random.Random(seed)
    raw = []
    for i, (lat, lon) in enumerate(walk_points([MAIN_GATE, CORNER, RICE_MILL])):
        lat, lon = offset(lat, lon, rng.uniform(-2, 2), rng.uniform(-2, 2))
        acc = rng.uniform(3, 8)
        if i in (40, 150):
            lat, lon = offset(lat, lon, 60.0, -45.0)  # multipath glitch
        if i in (70, 71, 72):
            acc = 45.0  # weak fixes under a tree
        raw.append({"lat": lat, "lon": lon, "acc": acc, "t": i * 1.1})
    return raw


LANDMARK = {"name": "notice board", "lat": None, "lon": None}


@pytest.fixture()
def routes_dir(tmp_path):
    d = tmp_path / "routes"
    board = offset(*offset(*MAIN_GATE, north_m=-120.0), east_m=-8.0)  # west of the path = right when walking south
    save_recorded_route(
        str(d), "Main Gate", "Rice Mill", helper_recording(),
        landmarks=[{"name": "notice board", "lat": board[0], "lon": board[1]}],
        meta={"max_accuracy_m": 20.0},
    )
    return str(d)


def _fix(lat, lon, t, bearing=None, speed=1.2):
    fix = {"lat": lat, "lon": lon, "accuracy": 4.0, "speed": speed, "fix_time": time.time() - 0.3,
           "received_at": t, "phone_time": str(t), "age": 0.3}
    if bearing is not None:
        fix["bearing"] = bearing
    return fix


@pytest.fixture()
def ro():
    from route_optimizer import RouteOptimizer

    return RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))


def _nav(ro, tmp_path, routes_dir=None):
    return TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
        recorded_routes_dir=routes_dir,
    )


def _walk(nav, path, t0, seed=7, noise_m=1.5):
    """Walk the user along path with live GPS noise; returns all spoken events."""
    rng = random.Random(seed)
    pts = walk_points(path, spacing_m=1.2)
    events = []
    for i, (lat, lon) in enumerate(pts[1:], start=1):
        prev = pts[i - 1]
        brg = (math.degrees(math.atan2(
            (lon - prev[1]) * math.cos(math.radians(lat)), lat - prev[0])) + 360.0) % 360.0
        nlat, nlon = offset(lat, lon, rng.uniform(-noise_m, noise_m), rng.uniform(-noise_m, noise_m))
        events += nav.update(_fix(nlat, nlon, t0 + i, bearing=brg), now=t0 + i)
        if not nav.active:
            break
    # stand at the end a few seconds
    for k in range(1, 4):
        if not nav.active:
            break
        events += nav.update(_fix(path[-1][0], path[-1][1], t0 + len(pts) + k, speed=0.0), now=t0 + len(pts) + k)
    return events


# ---------------------------------------------------------------------------
# Track cleaning and the route store
# ---------------------------------------------------------------------------

def test_clean_track_removes_glitches_and_finds_one_left_turn():
    coords = clean_track(helper_recording())
    true_len = haversine_m(*MAIN_GATE, *CORNER) + haversine_m(*CORNER, *RICE_MILL)
    route = RecordedRoute("Main Gate", "Rice Mill", coords)
    assert abs(route.length_m - true_len) < 0.08 * true_len, (route.length_m, true_len)
    # the 60 m glitches must be gone: every cleaned point stays near the real path
    for lat, lon in coords:
        near = min(haversine_m(lat, lon, p[0], p[1]) for p in walk_points([MAIN_GATE, CORNER, RICE_MILL], 2.0))
        assert near < 6.0
    details = build_route_details(route, *MAIN_GATE, {"spoken_name": "Rice Mill"})
    turns = build_turn_events_from_segments(details["segments"])
    assert [t["manoeuvre"] for t in turns] == ["turn left"]
    corner_dist = haversine_m(*MAIN_GATE, *CORNER)
    assert abs(turns[0]["dist_m"] - corner_dist) < 10.0


def test_store_matches_forward_and_reverse(routes_dir):
    store = RecordedRouteStore(routes_dir)
    assert len(store) == 1 and not store.errors
    fwd = store.candidates_for({"spoken_name": "Rice Mill", "osm_name": "Rice mill"})
    rev = store.candidates_for({"spoken_name": "Main Gate", "osm_name": "Main Gate"})
    assert len(fwd) == 1 and not fwd[0].is_reversed
    assert len(rev) == 1 and rev[0].is_reversed
    assert haversine_m(*rev[0].coords[-1], *MAIN_GATE) < 5.0
    assert store.candidates_for({"spoken_name": "Kalyani"}) == []
    assert store.all_landmark_names() == ["notice board"]
    assert route_filename("Main Gate", "Rice Mill") == "main_gate__to__rice_mill.json"


def test_join_mid_route_and_reject_far_start(routes_dir):
    store = RecordedRouteStore(routes_dir)
    dest = {"spoken_name": "Rice Mill"}
    mid = offset(*offset(*MAIN_GATE, north_m=-100.0), east_m=10.0)  # 10 m beside the path, 100 m in
    d = store.plan(mid[0], mid[1], dest)
    assert d is not None and d["approach_m"] > 5.0 and d["segments"][0]["is_approach"]
    full = store.plan(MAIN_GATE[0], MAIN_GATE[1], dest)
    assert d["road_distance_m"] < full["road_distance_m"] - 80.0
    far = offset(*mid, east_m=JOIN_RADIUS_M + 15.0)
    assert store.plan(far[0], far[1], dest) is None


def test_broken_route_file_is_skipped_not_fatal(tmp_path):
    d = tmp_path / "routes"
    d.mkdir()
    (d / "bad__to__file.json").write_text("{not json", encoding="utf-8")
    store = RecordedRouteStore(str(d))
    assert len(store) == 0 and len(store.errors) == 1


# ---------------------------------------------------------------------------
# Navigator end to end
# ---------------------------------------------------------------------------

def test_navigator_follows_recorded_route_to_arrival(ro, tmp_path, routes_dir):
    nav = _nav(ro, tmp_path, routes_dir)
    t0 = 1000.0
    handled, msgs = nav.handle_command("take me to rice mill", loc=_fix(*MAIN_GATE, t0, bearing=180.0), now=t0)
    assert handled and nav.active, msgs
    assert nav.active_recorded_route.startswith("Main Gate -> Rice Mill")
    assert msgs[0].startswith("Rice Mill.") and msgs[0].endswith("Starting.")

    events = _walk(nav, [MAIN_GATE, CORNER, RICE_MILL], t0)
    texts = [e[1] for e in events if e[1]]
    kinds = [e[0] for e in events]
    assert "recalculating" not in kinds, texts
    assert any(t.startswith("In ") and "turn left" in t for t in texts), texts
    assert "Turn left now." in texts, texts
    assert any(t.startswith("Passing the notice board") for t in texts), texts
    assert "You have arrived at Rice Mill." in texts, texts
    assert not nav.active


def test_navigator_uses_recorded_route_in_reverse(ro, tmp_path, routes_dir):
    nav = _nav(ro, tmp_path, routes_dir)
    t0 = 5000.0
    handled, _msgs = nav.handle_command("take me to main gate", loc=_fix(*RICE_MILL, t0, bearing=270.0), now=t0)
    assert handled and nav.active
    assert "recorded the other way" in nav.active_recorded_route
    events = _walk(nav, [RICE_MILL, CORNER, MAIN_GATE], t0, seed=11)
    texts = [e[1] for e in events if e[1]]
    assert "Turn right now." in texts, texts
    assert "You have arrived at Main Gate." in texts, texts


def test_drift_off_recorded_route_rejoins_it(ro, tmp_path, routes_dir):
    nav = _nav(ro, tmp_path, routes_dir)
    t0 = 9000.0
    nav.handle_command("take me to rice mill", loc=_fix(*MAIN_GATE, t0, bearing=180.0), now=t0)
    assert nav.active_recorded_route
    t = t0
    for i in range(1, 30):  # walk 35 m down the path
        t += 1
        nav.update(_fix(*offset(*MAIN_GATE, north_m=-1.2 * i), t, bearing=180.0), now=t)
    events = []
    for k in range(1, 8):  # drift 19 m east of the path
        t += 1
        p = offset(*offset(*MAIN_GATE, north_m=-35.0 - k), east_m=19.0)
        events += nav.update(_fix(*p, t, bearing=180.0), now=t)
    assert ("recalculating", "Recalculating.", True) in events
    assert nav.active and nav.active_recorded_route, "should rejoin the recorded path, not the map"
    assert nav.route_details["segments"][0].get("is_approach")


def test_map_route_when_not_near_any_recorded_route(ro, tmp_path, routes_dir):
    nav = _nav(ro, tmp_path, routes_dir)
    t0 = 12000.0
    guest_house_side = (13.321063, 77.149628)
    handled, _ = nav.handle_command("take me to rice mill", loc=_fix(*guest_house_side, t0), now=t0)
    assert handled and nav.active
    assert nav.active_recorded_route is None
    assert "recorded_route" not in nav.route_details


def test_navigator_without_routes_dir_is_unchanged(ro, tmp_path):
    nav = _nav(ro, tmp_path, None)
    assert nav.recorded_routes is None
    nav.handle_command("take me to rice mill", loc=_fix(*MAIN_GATE, 1.0, bearing=180.0), now=1.0)
    assert nav.active and nav.active_recorded_route is None
    nav.stop()
    assert nav._callout_places == nav._base_callout_places


def test_recorded_landmarks_join_voice_cache(routes_dir):
    import os

    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")  # headless machines have no sound card
    import assistant

    vocab = set(assistant.build_nav_vocabulary(
        str(PROJECT_ROOT / "destinations.json"), str(PROJECT_ROOT / "campus_graph.json"), routes_dir=routes_dir,
    ))
    for phrase in (
        "Passing the notice board on your right.",
        "Passing the notice board on your left.",
        "Passing the notice board ahead.",
        "after the notice board.",
    ):
        assert phrase in vocab
    base = set(assistant.build_nav_vocabulary(
        str(PROJECT_ROOT / "destinations.json"), str(PROJECT_ROOT / "campus_graph.json"),
    ))
    assert len(vocab - base) == 4


# ---------------------------------------------------------------------------
# Recorder tool
# ---------------------------------------------------------------------------

def test_route_recorder_waits_for_good_fix_and_marks_landmarks():
    from tools.record_route import RouteRecorder

    rec = RouteRecorder(max_accuracy_m=20.0)
    assert rec.add_fix({"lat": 13.32, "lon": 77.14, "accuracy": 35.0, "received_at": 1}, 1.0, 100.0) == "weak"
    assert not rec.started and rec.add_landmark("tree") is None
    assert rec.add_fix({"lat": 13.32, "lon": 77.14, "accuracy": 6.0, "received_at": 2}, 1.0, 101.0) == "good"
    assert rec.add_fix({"lat": 13.32, "lon": 77.14, "accuracy": 6.0, "received_at": 2}, 1.0, 102.0) == "dup"
    assert rec.add_fix({"lat": 13.3201, "lon": 77.14, "accuracy": 5.0, "received_at": 3}, 30.0, 103.0) == "old"
    assert rec.started and len(rec.points) == 1
    lm = rec.add_landmark("  big   tree ")
    assert lm["name"] == "big tree"
    assert rec.undo_landmark()["name"] == "big tree" and rec.landmarks == []
