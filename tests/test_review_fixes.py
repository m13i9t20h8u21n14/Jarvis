"""Regression tests for the 12 Dec code review fixes.

1. Starting a route away from the mapped road (building door, courtyard) must not trigger a
   false "Recalculating", and step counts must include the walk to the road.
2. The USB/adb keeper must not report a disconnect after one slow adb call.
3. The campus graph JSON is regenerated on a fresh clone and keeps GPS-recorded footpaths.
"""

import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from route_optimizer import APPROACH_MIN_M, RouteOptimizer  # noqa: E402
from tools.adb_gps_bridge import AdbReverseKeeper  # noqa: E402
from tools.export_campus_graph import ensure_campus_graph, export_campus_graph  # noqa: E402
from turn_by_turn_core import TurnByTurnNavigator  # noqa: E402

RICE_MILL_SPOT = (13.3201434, 77.1474681)


def _ro():
    return RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))


def _nav(ro, tmp_path):
    return TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )


def _offroad_start(ro, dist_m=28.0):
    """A point `dist_m` from the nearest mapped path, plus that path point."""
    snap = ro._snap_to_nearest_edge(*RICE_MILL_SPOT)
    road = (snap["lat"], snap["lon"])
    dlat, dlon = RICE_MILL_SPOT[0] - road[0], RICE_MILL_SPOT[1] - road[1]
    norm = math.hypot(dlat, dlon * math.cos(math.radians(road[0]))) or 1e-9
    k = (dist_m / 111320.0) / norm
    return (road[0] + dlat * k, road[1] + dlon * k), road


def _fix(lat, lon, t):
    return {"lat": lat, "lon": lon, "accuracy": 3.0, "speed": 1.2, "fix_time": time.time() - 0.3,
            "received_at": t, "phone_time": str(t), "age": 0.3}


def test_route_from_offroad_start_includes_walk_to_path(tmp_path):
    ro = _ro()
    start, road = _offroad_start(ro)
    details = ro.calculate_route_details(start[0], start[1], "Guest House", step_length=0.75)
    assert details["approach_m"] > 20.0
    assert details["segments"][0].get("is_approach") is True
    assert details["polyline_coords"][0] == start
    on_road = ro.calculate_route_details(road[0], road[1], "Guest House", step_length=0.75)
    assert on_road["approach_m"] == 0.0
    assert abs((details["road_distance_m"] - on_road["road_distance_m"]) - details["approach_m"]) < 3.0


def test_walking_to_the_road_is_not_off_route(tmp_path):
    ro = _ro()
    start, road = _offroad_start(ro)
    nav = _nav(ro, tmp_path)
    t0 = 1000.0
    handled, msgs = nav.handle_command("take me to guest house", loc=_fix(*start, t0), now=t0)
    assert handled and nav.active
    events = []
    for i in range(1, 40):
        f = min(1.0, (i * 1.2) / 28.0)
        lat = start[0] + (road[0] - start[0]) * f
        lon = start[1] + (road[1] - start[1]) * f
        events += nav.update(_fix(lat, lon, t0 + i), now=t0 + i)
    kinds = [e[0] for e in events]
    assert "recalculating" not in kinds
    assert nav.active


def test_standing_still_offroad_does_not_give_up(tmp_path):
    ro = _ro()
    start, _road = _offroad_start(ro)
    nav = _nav(ro, tmp_path)
    t0 = 5000.0
    nav.handle_command("take me to guest house", loc=_fix(*start, t0), now=t0)
    events = []
    for i in range(1, 70):
        events += nav.update(_fix(*start, t0 + i), now=t0 + i)
    assert not any(e[0] == "recalculating" for e in events)
    assert not any("can't find a path" in (e[1] or "") for e in events)
    assert nav.active


def test_approach_threshold_constant_is_small():
    assert 1.0 <= APPROACH_MIN_M <= 5.0


class _FakeAdb:
    def __init__(self):
        self.responses = []
        self.reverse_calls = []

    def list_devices(self):
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _keeper(fake, logs):
    return AdbReverseKeeper(
        "adb", port=8081, log=logs.append,
        list_devices_fn=fake.list_devices,
        reverse_fn=fake.reverse_calls.append,
        skew_fn=lambda serial: 0.0,
    )


def test_one_slow_adb_call_is_not_a_disconnect():
    fake, logs = _FakeAdb(), []
    k = _keeper(fake, logs)
    fake.responses = [["PHONE1"], TimeoutError("adb devices timed out after 15 s"), ["PHONE1"]]
    assert k.check(now=0.0) is True and fake.reverse_calls == ["PHONE1"]
    assert k.check(now=10.0) is True                 # single failure: still connected, no warning
    assert not any("not reachable" in m for m in logs)
    assert k.check(now=20.0) is True
    assert fake.reverse_calls == ["PHONE1"]          # no needless re-apply


def test_three_failures_disconnect_then_reconnect_reapplies_reverse():
    fake, logs = _FakeAdb(), []
    k = _keeper(fake, logs)
    fake.responses = [["PHONE1"], [], [], [], ["PHONE1"]]
    k.check(now=0.0)
    k.check(now=10.0)
    k.check(now=20.0)
    assert k.connected is True
    k.check(now=30.0)
    assert k.connected is False
    assert sum("not reachable" in m for m in logs) == 1
    k.check(now=40.0)
    assert k.connected is True and fake.reverse_calls == ["PHONE1", "PHONE1"]


def test_keeper_checks_less_often_when_connected():
    fake, logs = _FakeAdb(), []
    k = _keeper(fake, logs)
    fake.responses = [["PHONE1"]]
    k.check(now=0.0)
    assert not k.due(now=k.CONNECTED_CHECK_SEC - 0.5)
    assert k.due(now=k.CONNECTED_CHECK_SEC + 0.1)


def test_campus_graph_generated_and_recorded_paths_kept(tmp_path):
    ro = _ro()
    out = tmp_path / "campus_graph.json"
    ensure_campus_graph(out, PROJECT_ROOT / "siddaganga.osm", PROJECT_ROOT / "destinations.json",
                        route_optimizer=ro, log=lambda m: None)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["nodes"] and data["edges"] and data["main_gate"]
    assert len(data["destinations"]) >= 10

    # simulate a footpath recorded with tools/record_path.py, then re-export
    data["nodes"].append({"id": "custom_1", "lat": 13.3205, "lon": 77.1480})
    data["edges"].append({"u": "custom_1", "v": data["nodes"][0]["id"], "custom": True, "highway": "footway",
                          "name": "Recorded Footpath", "length_m": 12.0,
                          "geometry": [[13.3205, 77.1480], [data["nodes"][0]["lat"], data["nodes"][0]["lon"]]]})
    out.write_text(json.dumps(data), encoding="utf-8")
    payload = export_campus_graph(PROJECT_ROOT / "siddaganga.osm", PROJECT_ROOT / "destinations.json", out,
                                  route_optimizer=ro)
    assert payload["metadata"]["custom_edges"] == 1
    assert any(e.get("custom") for e in json.loads(out.read_text(encoding="utf-8"))["edges"])


def test_stale_fix_says_phone_not_sending_vs_backlog():
    import gps_receiver as gr

    now = 1_000_000.0
    # last fix received 60 s ago and nothing since: the phone stopped sending
    msg = gr.describe_stale_fix({"received_at": now - 60.0}, age=62.0, now=now)
    assert "NO new GPS fix received for 60s" in msg and "backlog" not in msg
    # an old fix that was JUST received: Traccar uploading its backlog
    msg = gr.describe_stale_fix({"received_at": now - 0.5}, age=300.0, now=now)
    assert "backlog" in msg


def test_uncertain_voice_match_confirms_place_by_real_name(tmp_path):
    ro = _ro()
    nav = _nav(ro, tmp_path)
    kalyani = next(d for d in nav.destinations if d["spoken_name"] == "Kalyani")
    soundalike = next((a for a in kalyani.get("vosk_aliases", []) if a), None) or kalyani["aliases"][0]
    handled, msgs = nav.handle_command(f"go to {soundalike}", loc=None, force_confirm=True,
                                       heard_text=f"steps to {soundalike}")
    assert handled and msgs == ["Did you mean Kalyani? Say yes or no."]
    assert nav.pending_confirmation["dest"]["spoken_name"] == "Kalyani"
