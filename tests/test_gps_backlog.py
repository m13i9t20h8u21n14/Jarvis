"""Field bug 12 Dec: Traccar uploaded minutes-old saved fixes after the receiver started.

Jarvis correctly ignored them but only said "Waiting for GPS." with no reason, and the
"best recent fix" picker could return a position from seconds earlier while moving.
"""

import datetime as dt
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import gps_receiver as gr  # noqa: E402
from route_optimizer import RouteOptimizer  # noqa: E402
from turn_by_turn_core import TurnByTurnNavigator  # noqa: E402

INSIDE_MUTT = (13.3201434, 77.1474681)  # Rice Mill test spot inside Siddaganga Mutt


def _traccar(lat, lon, acc, age_s, speed=0.0):
    ts = dt.datetime.fromtimestamp(time.time() - age_s, dt.timezone.utc).isoformat().replace("+00:00", "Z")
    return {"location": {"timestamp": ts, "coords": {"latitude": lat, "longitude": lon,
                                                     "accuracy": acc, "speed": speed}}}


def _save(gfile, lat, lon, acc, age_s, speed=0.0):
    return gr.save_latest_gps(gr.parse_gps_payload(_traccar(lat, lon, acc, age_s, speed)), filename=str(gfile))


def _nav(tmp_path):
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )
    return ro, nav


def test_traccar_backlog_is_explained_not_silent(tmp_path, capsys):
    gfile = tmp_path / "latest_gps.json"
    for i, age in enumerate(range(900, 600, -10)):  # in order, but 10-15 minutes old
        assert _save(gfile, 13.3387, 77.11425 + i * 1e-5, 1.8, age)
    gr._MISSING_FIX_LOG["t"] = 0.0
    loc = gr.get_best_recent_location(filename=str(gfile), max_accuracy_m=30.0)
    assert loc is None
    out = capsys.readouterr().out
    assert "OLD" in out and "Traccar backlog" in out

    _ro, nav = _nav(tmp_path)
    handled, msgs = nav.handle_command("take me to library", loc=loc)
    assert handled and msgs == ["Waiting for GPS."]
    assert nav.pending_route is not None


def test_validate_reports_old_fix_reason(tmp_path, capsys):
    ro, _nav_obj = _nav(tmp_path)
    fix = {"lat": INSIDE_MUTT[0], "lon": INSIDE_MUTT[1], "accuracy": 2.0, "speed": 0.0,
           "fix_time": time.time() - 400.0}
    valid, msg = ro.validate_gps_fix({**fix, "age": 400.0}, for_start=True)
    assert not valid and msg == "Waiting for location."
    assert "OLD" in (ro.last_reject_reason or "")
    assert "[GPS Reject]" in capsys.readouterr().out


def test_newest_fix_preferred_while_moving(tmp_path):
    gfile = tmp_path / "latest_gps.json"
    assert _save(gfile, 13.3323, 77.1265, 1.9, 0.6)                # older, slightly better
    assert _save(gfile, 13.3375, 77.1183, 2.4, 0.2, speed=11.0)    # newer, user has moved
    loc = gr.get_best_recent_location(filename=str(gfile), max_accuracy_m=30.0)
    assert loc is not None and abs(loc.lat - 13.3375) < 1e-6


def test_much_worse_newest_falls_back_to_recent_good(tmp_path):
    gfile = tmp_path / "latest_gps.json"
    assert _save(gfile, 13.3323, 77.1265, 3.0, 0.6)
    # 25 m is > 2x AND >= 10 m worse than 3 m: the receiver keeps the good stored fix
    assert not _save(gfile, 13.3330, 77.1270, 25.0, 0.2)
    loc = gr.get_best_recent_location(filename=str(gfile), max_accuracy_m=30.0)
    assert loc is not None and loc.accuracy == 3.0


def test_small_accuracy_change_does_not_reject(tmp_path):
    ro, _nav_obj = _nav(tmp_path)
    now = time.time()
    good = {"lat": INSIDE_MUTT[0], "lon": INSIDE_MUTT[1], "accuracy": 1.4, "speed": 0.0, "fix_time": now - 0.5}
    assert ro.validate_gps_fix({**good, "age": 0.5}, for_start=True)[0]
    # 3.1 m is "2x worse" than 1.4 m but only 1.7 m worse - must still be accepted
    newer = {"lat": INSIDE_MUTT[0], "lon": INSIDE_MUTT[1], "accuracy": 3.1, "speed": 0.0, "fix_time": now - 0.2}
    assert ro.validate_gps_fix({**newer, "age": 0.2}, for_start=True)[0]


def test_fresh_fix_outside_says_distance_and_inside_starts(tmp_path):
    gfile = tmp_path / "latest_gps.json"
    ro, nav = _nav(tmp_path)
    assert _save(gfile, 13.3323183, 77.1265333, 2.0, 0.3, speed=0.0)
    loc = gr.get_best_recent_location(filename=str(gfile), max_accuracy_m=ro.start_max_accuracy_m)
    handled, msgs = nav.handle_command("take me to library", loc=loc)
    assert handled and msgs[0].startswith("You are about") and "outside Siddaganga Mutt" in msgs[0]

    gfile2 = tmp_path / "latest_gps2.json"
    assert _save(gfile2, INSIDE_MUTT[0], INSIDE_MUTT[1], 2.0, 0.3)
    loc2 = gr.get_best_recent_location(filename=str(gfile2), max_accuracy_m=ro.start_max_accuracy_m)
    handled, msgs = nav.handle_command("take me to library", loc=loc2)
    assert handled and nav.active and msgs[0].endswith("Starting.")
    nav.stop()


def test_receiver_log_is_summarised(monkeypatch):
    monkeypatch.setattr(gr, "_GPS_LOG_STATE", {"window_start": 0.0, "count": 0, "ignored": 0, "last": None,
                                                "first_printed": False, "backlog_last_print": 0.0,
                                                "backlog_count": 0})
    t0 = 1_000_000.0
    payload = {"lat": 1.0, "lon": 2.0, "accuracy": 2.0, "speed": 0.0, "fix_time": t0}
    assert len(gr.log_received_fix("POST", payload, True, now=t0, verbose=False)) == 1   # first fix printed
    for k in range(1, 9):
        p = dict(payload, fix_time=t0 + k)
        assert gr.log_received_fix("POST", p, True, now=t0 + k, verbose=False) == []      # quiet
    lines = gr.log_received_fix("POST", dict(payload, fix_time=t0 + 10.5), True, now=t0 + 10.5, verbose=False)
    assert len(lines) == 1 and "fixes in last" in lines[0]
    old = gr.log_received_fix("POST", dict(payload, fix_time=t0 - 500), True, now=t0 + 11, verbose=False)
    assert any("OLD saved fix" in line for line in old)
