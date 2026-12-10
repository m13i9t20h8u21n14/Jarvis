import csv
import glob
import math
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gps_receiver import LocationResult, get_current_location, parse_gps_payload, save_latest_gps
from config_manager import get_nav_tuning
from route_optimizer import RouteOptimizer
from turn_by_turn import (
    NAV_LOG_HEADERS,
    NavLogger,
    TurnByTurnNavigator,
    classify_manoeuvre,
    format_road_name,
    match_destination,
)
from turn_by_turn_core import (
    PolylineProjector,
    TurnByTurnNavigator as CoreTurnByTurnNavigator,
    match_destination as core_match_destination,
)


def offset_lat_lon(lat, lon, north_m=0.0, east_m=0.0):
    d_lat = north_m / 111320.0
    d_lon = east_m / (111320.0 * math.cos(math.radians(lat)))
    return lat + d_lat, lon + d_lon


def make_fix(lat, lon, t_sec, speed=1.35, bearing=0.0, accuracy=4.0):
    return LocationResult(
        {
            "lat": lat,
            "lon": lon,
            "accuracy": accuracy,
            "bearing": bearing,
            "speed": speed,
            "phone_time": f"2026-11-25T18:30:{int(t_sec):05d}",
            "received_at": 1000.0 + float(t_sec),
        },
        age=0.2,
    )


def build_recorded_track(polyline_coords, ro, step_speed=1.35, noise_m=5.0, seed=42):
    """Sample 1 s interval GPS fixes along polyline_coords with +-noise_m jitter."""
    rng = random.Random(seed)
    track = []
    t = 0.0
    for (lat1, lon1), (lat2, lon2) in zip(polyline_coords[:-1], polyline_coords[1:]):
        seg_m = ro.haversine(lat1, lon1, lat2, lon2)
        if seg_m < 0.2:
            continue
        brg = ro.bearing(lat1, lon1, lat2, lon2)
        n_steps = max(1, int(round(seg_m / step_speed)))
        for s in range(n_steps):
            frac = s / float(n_steps)
            lat = lat1 + frac * (lat2 - lat1)
            lon = lon1 + frac * (lon2 - lon1)
            dn = rng.uniform(-noise_m, noise_m)
            de = rng.uniform(-noise_m, noise_m)
            n_lat, n_lon = offset_lat_lon(lat, lon, north_m=dn, east_m=de)
            track.append((n_lat, n_lon, t, step_speed, brg))
            t += 1.0
    # Final point right at end entrance
    end_lat, end_lon = polyline_coords[-1]
    track.append((end_lat, end_lon, t, step_speed, 0.0))
    return track


def test_commands_aliases_and_disambiguation():
    tmp_dir = tempfile.mkdtemp(prefix="nav_test_")
    try:
        log_path = os.path.join(tmp_dir, "nav_log.csv")
        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        nav = TurnByTurnNavigator(ro, step_length=0.75, destinations_path=str(PROJECT_ROOT / "destinations.json"), log_path=log_path)

        # Ensure all 14 destinations loaded and spoken names are normalized (not raw ALL-CAPS)
        assert len(nav.destinations) == 14
        for d in nav.destinations:
            assert not d["spoken_name"].isupper(), f"Unnormalized ALL-CAPS spoken_name: {d['spoken_name']}"

        # Whisper-likely Kannada & alias variants
        for q, expected_spoken in [
            ("take me to dining hall", "Dining Hall"),
            ("take me to dinning hall", "Dining Hall"),
            ("take me to post office", "Post Office"),
            ("take me to samudaya bhavan", "Samudaya Bhavana"),
            ("take me to kalyana mandapa", "Kalyana Mantapa"),
            ("take me to shivakumar gaddugay", "Shivakumar Swamiji Gadduge"),
            ("take me to kalyani", "Kalyani"),
            ("take me to main gate", "Main Gate"),
        ]:
            clean_q = q.replace("take me to ", "")
            status, m = match_destination(clean_q, nav.destinations)
            assert status == "match" and m["spoken_name"] == expected_spoken, (q, status, m)

        # Ambiguous query -> asks Did you mean A or B?
        in_loc = make_fix(13.3224522, 77.1466293, t_sec=0)
        handled, msgs = nav.handle_command("take me to gadduge", loc=in_loc, now=0.0)
        assert handled and msgs[0].startswith("Did you mean ") and "Gadduge" in msgs[0]
        # Disambiguate follow-up
        handled, msgs = nav.handle_command("shivakumar", loc=in_loc, now=1.0)
        assert handled and msgs[0].startswith("Shivakumar Swamiji Gadduge.") and msgs[0].endswith("Starting.")
        assert nav.active

        # Repeat command
        handled, msgs = nav.handle_command("repeat", loc=in_loc, now=2.0)
        assert handled and msgs[0].startswith("Shivakumar Swamiji Gadduge.")

        # Stop command
        handled, msgs = nav.handle_command("stop navigation", loc=in_loc, now=3.0)
        assert handled and msgs == ["Navigation stopped."] and not nav.active

        # Unknown place
        handled, msgs = nav.handle_command("take me to taj mahal palace", loc=in_loc, now=4.0)
        assert handled and msgs == ["I don't know that place."]

        # Where am I & list places
        handled, msgs = nav.handle_command("where am i", loc=in_loc, now=5.0)
        assert handled and "steps from" in msgs[0]
        handled, msgs = nav.handle_command("list places", loc=in_loc, now=6.0)
        assert handled and "Dining Hall" in msgs[0] and "DINING HALL" not in msgs[0]
        print("[PASS] destinations.json matching, disambiguation, and local commands.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_manoeuvre_classification_and_heading_and_stationary():
    assert classify_manoeuvre(0.0) is None
    assert classify_manoeuvre(25.0) is None
    assert classify_manoeuvre(-29.0) is None
    assert classify_manoeuvre(90.0) == "turn right"
    assert classify_manoeuvre(-90.0) == "turn left"
    assert classify_manoeuvre(165.0) == "make a U-turn"
    assert classify_manoeuvre(-170.0) == "make a U-turn"
    assert format_road_name("dining hall road") == "Dining Hall Road"
    assert format_road_name("Unnamed") is None


def test_recorded_track_main_gate_to_dining_hall_and_hazard():
    tmp_dir = tempfile.mkdtemp(prefix="nav_track_")
    try:
        log_path = os.path.join(tmp_dir, "nav_log.csv")
        # Create pre-existing non-empty log to test rotation when data rows exist
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(NAV_LOG_HEADERS)
            writer.writerow(["2026-11-26T00:00:00.000", "", "", "", "", "command", "old session", "20261126_000000"])

        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        nav = TurnByTurnNavigator(ro, step_length=0.75, destinations_path=str(PROJECT_ROOT / "destinations.json"), log_path=log_path)

        rotated_files = [p for p in glob.glob(os.path.join(tmp_dir, "nav_log_*.csv"))]
        assert len(rotated_files) == 1, f"Expected rotated log file, got {rotated_files}"

        mg_lat, mg_lon = ro.main_gate
        start_loc = make_fix(mg_lat, mg_lon, t_sec=0, speed=1.35, bearing=86.0)
        handled, start_msgs = nav.handle_command("take me to dining hall", loc=start_loc, now=0.0)
        assert handled and start_msgs[0].startswith("Dining Hall.") and start_msgs[0].endswith("Starting.")

        # Build recorded 1 s GPS track with +-5 m noise along Main Gate -> Dining Hall
        poly = nav.route_details["polyline_coords"]
        track = build_recorded_track(poly, ro, step_speed=1.35, noise_m=5.0, seed=7)

        spoken_timeline = []
        hazard_injected = False
        stationary_tested = False

        for idx, (lat, lon, t_sec, spd, brg) in enumerate(track):
            # Keep speed <= 0.5 mid-track once to verify heading stays locked at last good heading
            if idx == 10:
                prev_h = nav.current_heading
                low_spd_loc = make_fix(lat, lon, t_sec, speed=0.2, bearing=250.0)
                nav.update(low_spd_loc, now=t_sec, hazard_active=False)
                assert nav.current_heading == prev_h, "Heading must NOT update when speed <= 0.5 m/s"
                continue

            # Inject a mid-route hazard right before turning onto Dining Hall Road (near idx 80% of track)
            if not hazard_injected and idx == int(len(track) * 0.80):
                hazard_injected = True
                h_loc = make_fix(lat, lon, t_sec, speed=spd, bearing=brg)
                # Active hazard blocks nav speech
                blocked = nav.update(h_loc, now=t_sec, hazard_active=True)
                assert blocked == []
                nav.on_hazard_spoken("Stop. Person ahead. 2 steps.", loc=h_loc)
                spoken_timeline.append(("hazard", t_sec, "Stop. Person ahead. 2 steps."))
                # Next tick after hazard ends repeats pending nav instruction cleanly
                after_h = nav.update(make_fix(lat, lon, t_sec + 1.0, speed=spd, bearing=brg), now=t_sec + 1.0, hazard_active=False)
                for ev_t, txt, _net in after_h:
                    spoken_timeline.append((ev_t, t_sec + 1.0, txt))
                continue

            # Stationary 20 s test near idx 30%
            if not stationary_tested and idx == int(len(track) * 0.30):
                stationary_tested = True
                s_loc0 = make_fix(lat, lon, t_sec, speed=0.1, bearing=brg)
                nav.update(s_loc0, now=t_sec, hazard_active=False)
                # Fast-forward 21s stationary
                s_loc1 = make_fix(lat, lon, t_sec + 21.0, speed=0.1, bearing=brg)
                rep_ev = nav.update(s_loc1, now=t_sec + 21.0, hazard_active=False)
                assert any(txt == nav.last_instruction for _, txt, _ in rep_ev), f"Expected stationary repeat, got {rep_ev}"
                # Move anchor back to real time before continuing
                nav.anchor_time = t_sec

            loc = make_fix(lat, lon, t_sec, speed=spd, bearing=brg)
            events = nav.update(loc, now=t_sec, hazard_active=False)
            for ev_t, txt, _net in events:
                spoken_timeline.append((ev_t, t_sec, txt))
            if not nav.active:
                break

        all_texts = [txt for _, _, txt in spoken_timeline]
        print("\n--- Recorded Track Spoken Timeline ---")
        for ev_t, ts, txt in spoken_timeline:
            print(f"  t={ts:5.1f}s [{ev_t:12s}] {txt}")

        assert any("Continue straight." in t and "Dining Hall" in t for t in all_texts), "Missing 40-step straight callout"
        assert any(t.startswith("In ") and "turn right" in t for t in all_texts), "Missing 20-step advance turn callout"
        assert any("Turn right onto Dining Hall Road now." in t for t in all_texts), "Missing road-named Turn right now"
        assert any("You have arrived at Dining Hall." in t for t in all_texts), "Missing arrival announcement"
        assert all("DINING HALL" not in t for t in all_texts), "Raw ALL-CAPS OSM name leaked into speech!"

        # Check hazard precedence & repeat
        haz_idx = next(i for i, (ev_t, _, _) in enumerate(spoken_timeline) if ev_t == "hazard")
        assert spoken_timeline[haz_idx + 1][0] == "instruction", "Expected repeated pending instruction right after hazard!"

        # Verify nav_log.csv contents
        with open(log_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == NAV_LOG_HEADERS
        assert "session_id" in NAV_LOG_HEADERS
        logged_types = {r[5] for r in rows[1:]}
        assert {"command", "instruction", "hazard", "arrival"}.issubset(logged_types), logged_types
        assert all(r[7] == nav.logger.session_id for r in rows[1:])
        print("[PASS] Main Gate -> Dining Hall noisy track, hazard preemption, heading & log rotation.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_off_route_recalculation():
    tmp_dir = tempfile.mkdtemp(prefix="nav_offroute_")
    try:
        log_path = os.path.join(tmp_dir, "nav_log.csv")
        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        nav = TurnByTurnNavigator(ro, step_length=0.75, destinations_path=str(PROJECT_ROOT / "destinations.json"), log_path=log_path)

        mg_lat, mg_lon = ro.main_gate
        nav.handle_command("take me to dining hall", loc=make_fix(mg_lat, mg_lon, 0), now=0.0)
        assert nav.active

        # Deviate 35m south of the Main Gate road (still inside campus, > 15m from route)
        d_lat, d_lon = offset_lat_lon(mg_lat, mg_lon, north_m=-35.0, east_m=60.0)
        assert nav.update(make_fix(d_lat, d_lon, 1), now=1.0) == []
        assert nav.off_route_streak == 1
        assert nav.update(make_fix(d_lat, d_lon, 2), now=2.0) == []
        assert nav.off_route_streak == 2
        ev3 = nav.update(make_fix(d_lat, d_lon, 3), now=3.0)
        assert ev3 == [("recalculating", "Recalculating.", True)], f"Expected Recalculating on 3rd off-route fix, got {ev3}"
        assert nav.off_route_streak == 0 and nav.active

        with open(log_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert any(r[5] == "recalculating" and r[6] == "Recalculating." for r in rows[1:])
        print("[PASS] Off-route (>15m for 3 consecutive fixes) triggers Recalculating & re-route.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_water_tank_kalyani_stops_at_road_no_open_ground_leg():
    tmp_dir = tempfile.mkdtemp(prefix="nav_kalyani_")
    try:
        log_path = os.path.join(tmp_dir, "nav_log.csv")
        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        nav = TurnByTurnNavigator(ro, step_length=0.75, destinations_path=str(PROJECT_ROOT / "destinations.json"), log_path=log_path)

        kalyani_dest = next(d for d in nav.destinations if d["osm_name"] == "KALYANI")
        assert kalyani_dest["is_water"] is True
        # Target must lie directly on the road network (0.0 m snap distance), not inside the pond
        snap = ro._snap_to_nearest_edge(kalyani_dest["lat"], kalyani_dest["lon"])
        assert snap["dist_m"] < 0.1, f"Kalyani target must sit on road network, got {snap['dist_m']:.2f}m away"

        # Route details from Main Gate -> Kalyani must have 0.0 m last leg and no open-ground entrance instruction
        mg_lat, mg_lon = ro.main_gate
        details = ro.calculate_route_details(mg_lat, mg_lon, "KALYANI", step_length=0.75, spoken_name="Kalyani")
        assert details["last_leg_m"] == 0.0
        assert details["last_leg_instruction"] is None
        assert details["target_lat"] == details["network_end_lat"]
        assert details["target_lon"] == details["network_end_lon"]
        assert all("entrance" not in inst.lower() for inst in details["instructions"])

        # Recorded track from Main Gate -> Kalyani ends safely at road edge with water caution
        start_loc = make_fix(mg_lat, mg_lon, t_sec=0, speed=1.35, bearing=86.0)
        handled, msgs = nav.handle_command("take me to kalyani", loc=start_loc, now=0.0)
        assert handled and msgs == ["Did you mean Kalyani? Say yes or no."] and not nav.active
        handled, msgs = nav.handle_command("yes", loc=start_loc, now=0.5)
        assert handled and msgs[0].startswith("Kalyani.") and msgs[0].endswith("Starting.")

        track = build_recorded_track(nav.route_details["polyline_coords"], ro, step_speed=1.35, noise_m=3.0, seed=11)
        spoken = []
        for lat, lon, t_sec, spd, brg in track:
            events = nav.update(make_fix(lat, lon, t_sec, speed=spd, bearing=brg), now=t_sec, hazard_active=False)
            for ev_t, txt, _ in events:
                spoken.append((ev_t, txt))
            if not nav.active:
                break

        texts = [t for _, t in spoken]
        assert not nav.active, "Navigation must end upon reaching Kalyani road point"
        assert all("entrance" not in t.lower() for t in texts), f"Unexpected open-ground leg: {texts}"
        assert all("You have arrived" not in t for t in texts), f"Should use water warning instead of 'You have arrived': {texts}"
        assert "Water tank ahead in about 20 steps, slow down." in texts, f"Missing <40m water early warning: {texts}"
        assert spoken[-1] == ("arrival", "You are near Kalyani. Caution: water tank ahead. Stop here."), spoken[-1]
        print("[PASS] Kalyani (natural=water): stops at 25m water radius with early warning & water tank caution.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_nav_logger_rotation_retention_and_session_id():
    tmp_dir = tempfile.mkdtemp(prefix="nav_logger_")
    try:
        log_path = os.path.join(tmp_dir, "nav_log.csv")

        # Default location points inside logs/ instead of project root
        assert NavLogger.DEFAULT_LOG_PATH == os.path.join("logs", "nav_log.csv")
        assert NavLogger.MAX_ROTATED_FILES == 20

        # 1. Start fresh -> only header written; starting again reuses empty log without rotating
        _logger1 = NavLogger(log_path=log_path, session_id="20261127_100000")
        _logger2 = NavLogger(log_path=log_path, session_id="20261127_100001")
        assert glob.glob(os.path.join(tmp_dir, "nav_log_*.csv")) == []

        # 2. Write a data row, then rotate across 25 sessions -> keep at most 20 rotated files
        _logger2.log("command", "go to dining hall")
        for i in range(25):
            logger = NavLogger(log_path=log_path, session_id=f"20261127_1001{i:02d}")
            logger.log("instruction", f"step {i}")

        rotated = sorted(glob.glob(os.path.join(tmp_dir, "nav_log_*.csv")))
        assert len(rotated) == 20, f"Expected 20 retained rotated files, got {len(rotated)}"

        # Verify current nav_log.csv contains header + 8 columns including session_id
        with open(log_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == NAV_LOG_HEADERS
        assert rows[1][-1] == "20261127_100124"

        # 3. With rotate=False, a single file can hold multiple sessions distinguished by session_id
        shared_path = os.path.join(tmp_dir, "shared_nav_log.csv")
        s1 = NavLogger(log_path=shared_path, rotate=False, session_id="session_A")
        s1.log("command", "first session event")
        s2 = NavLogger(log_path=shared_path, rotate=False, session_id="session_B")
        s2.log("command", "second session event")
        assert glob.glob(os.path.join(tmp_dir, "shared_nav_log_*.csv")) == []
        with open(shared_path, "r", encoding="utf-8") as f:
            shared_rows = list(csv.reader(f))
        assert len(shared_rows) == 3
        assert shared_rows[0] == NAV_LOG_HEADERS
        assert shared_rows[1][-1] == "session_A"
        assert shared_rows[2][-1] == "session_B"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_route_length_consistency_last_leg_and_arrival():
    """
    Regression test for Bug #1 & outdoor config tuning:
    For Dining Hall, Guest House, and Kalyani from Main Gate, road_distance_m and polyline length
    must match within 1 m, and last_leg + arrival (and water caution for Kalyani) must fire.
    """
    tuning = get_nav_tuning()
    assert tuning["arrival_radius_m"] == 10.0
    assert tuning["water_caution_radius_m"] == 25.0
    assert tuning["turn_now_distance_m"] == 7.0

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    mg_lat, mg_lon = ro.main_gate

    for NavCls in (TurnByTurnNavigator, CoreTurnByTurnNavigator):
        tmp_dir = tempfile.mkdtemp(prefix="nav_reg_")
        try:
            nav = NavCls(
                ro,
                step_length=0.75,
                destinations_path=str(PROJECT_ROOT / "destinations.json"),
                log_path=os.path.join(tmp_dir, "nav_log.csv"),
            )
            assert nav.arrival_radius_m == 10.0
            assert nav.water_caution_radius_m == 25.0
            assert nav.turn_now_distance_m == 7.0

            for cmd, osm_key, is_water in [
                ("take me to dining hall", "DINING HALL", False),
                ("take me to guest house", "Gosala Siddeshwara(mutt) Guest House", False),
                ("take me to kalyani", "KALYANI", True),
            ]:
                start_loc = make_fix(mg_lat, mg_lon, t_sec=0, speed=1.2, bearing=86.0)
                handled, _start_msgs = nav.handle_command(cmd, loc=start_loc, now=0.0)
                if getattr(nav, "pending_confirmation", None) is not None:
                    handled, _start_msgs = nav.handle_command("yes", loc=start_loc, now=0.5)
                assert handled and nav.active

                det = nav.route_details
                poly = det["polyline_coords"]
                hav_poly_m = sum(ro.haversine(a[0], a[1], b[0], b[1]) for a, b in zip(poly[:-1], poly[1:]))
                proj_len_m = PolylineProjector(poly).seg_cum_m[-1]
                assert abs(det["road_distance_m"] - hav_poly_m) < 1.0, (NavCls.__name__, osm_key, det["road_distance_m"], hav_poly_m)
                assert abs(det["road_distance_m"] - proj_len_m) < 1.0, (NavCls.__name__, osm_key, det["road_distance_m"], proj_len_m)

                pts = list(poly)
                if not is_water:
                    end_pt = (det["target_lat"], det["target_lon"])
                    if ro.haversine(pts[-1][0], pts[-1][1], end_pt[0], end_pt[1]) > 0.5:
                        pts.append(end_pt)
                track = build_recorded_track(pts, ro, step_speed=1.2, noise_m=0.0, seed=1)

                spoken = []
                for lat, lon, t_sec, spd, brg in track:
                    evs = nav.update(make_fix(lat, lon, t_sec, speed=spd, bearing=brg), now=t_sec, hazard_active=False)
                    spoken.extend(evs)
                    if not nav.active:
                        break

                texts = [txt for _t, txt, _n in spoken]
                assert not nav.active, f"{NavCls.__name__} did not stop cleanly on {osm_key}"
                if is_water:
                    assert "Water tank ahead in about 20 steps, slow down." in texts, (NavCls.__name__, texts)
                    assert any("Caution: water tank ahead. Stop here." in txt for txt in texts), (NavCls.__name__, texts)
                    assert all("entrance" not in txt.lower() for txt in texts)
                    early_idx = texts.index("Water tank ahead in about 20 steps, slow down.")
                    stop_idx = next(i for i, t in enumerate(texts) if "Caution: water tank ahead. Stop here." in t)
                    assert early_idx < stop_idx, (NavCls.__name__, texts)
                else:
                    assert any("entrance" in txt.lower() for txt in texts), (NavCls.__name__, osm_key, texts)
                    assert any(txt.startswith("You have arrived at ") for txt in texts), (NavCls.__name__, osm_key, texts)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_gadduge_fuzzy_match_specific_vs_ambiguous():
    """
    Regression test for Bug #2:
    'shivakumar gaddugay' -> Shivakumar Swamiji Gadduge with no ambiguity prompt;
    bare 'gadduge' -> still asks which one.
    """
    tmp_dir = tempfile.mkdtemp(prefix="nav_gadduge_")
    try:
        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        mg_loc = make_fix(ro.main_gate[0], ro.main_gate[1], t_sec=0)
        for NavCls, matcher in (
            (TurnByTurnNavigator, match_destination),
            (CoreTurnByTurnNavigator, core_match_destination),
        ):
            nav = NavCls(
                ro,
                destinations_path=str(PROJECT_ROOT / "destinations.json"),
                log_path=os.path.join(tmp_dir, f"{NavCls.__name__}.csv"),
            )
            st_spec, m_spec = matcher("shivakumar gaddugay", nav.destinations)
            assert st_spec == "match" and m_spec["spoken_name"] == "Shivakumar Swamiji Gadduge", (NavCls.__name__, st_spec, m_spec)

            handled, msgs = nav.handle_command("take me to shivakumar gaddugay", loc=mg_loc, now=0.0)
            assert handled and " or shri atavi" not in msgs[0].lower() and "Shivakumar Swamiji Gadduge" in msgs[0]
            if nav.pending_confirmation is not None:
                handled_y, msgs_y = nav.handle_command("yes", loc=mg_loc, now=0.5)
                assert handled_y and msgs_y[0].startswith("Shivakumar Swamiji Gadduge.")
            nav.stop()

            st_amb, pair = matcher("gadduge", nav.destinations)
            assert st_amb == "ambiguous" and len(pair) == 2, (NavCls.__name__, st_amb, pair)

            handled2, msgs2 = nav.handle_command("take me to gadduge", loc=mg_loc, now=1.0)
            assert handled2 and msgs2[0] == "Did you mean Shivakumar Swamiji Gadduge or Shri Atavi Shivayogi Gadduge?", (NavCls.__name__, msgs2)
            nav.stop()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_buffered_stale_and_out_of_order_burst():
    """
    A burst of 5 buffered fixes 2-10 minutes old (including out-of-order arrivals)
    followed by 1 fresh fix: only the fresh fix reaches navigation, with zero cues from old ones.
    """
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    mg_lat, mg_lon = ro.main_gate

    for NavCls in (TurnByTurnNavigator, CoreTurnByTurnNavigator):
        tmp_dir = tempfile.mkdtemp(prefix="nav_burst_")
        try:
            gps_file = os.path.join(tmp_dir, "latest_gps.json")
            nav = NavCls(
                ro,
                step_length=0.75,
                destinations_path=str(PROJECT_ROOT / "destinations.json"),
                log_path=os.path.join(tmp_dir, "nav_log.csv"),
            )

            base_now = time.time()
            # Start route with a fresh fix 2 s ago at Main Gate
            start_payload = parse_gps_payload({
                "location": {
                    "timestamp": datetime.fromtimestamp(base_now - 2.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "coords": {"latitude": mg_lat, "longitude": mg_lon, "accuracy": 4.0, "speed": 1.2, "heading": 86.0},
                }
            })
            assert save_latest_gps(start_payload, filename=gps_file) is True
            start_loc = get_current_location(filename=gps_file)
            handled, msgs = nav.handle_command("take me to dining hall", loc=start_loc, now=base_now)
            assert handled and msgs[0].startswith("Dining Hall.") and nav.active, (NavCls.__name__, msgs)

            poly = nav.route_details["polyline_coords"]
            # Sample points down the route (~40 m, ~130 m, turn zone, etc.)
            track = build_recorded_track(poly, ro, step_speed=1.2, noise_m=0.0, seed=1)

            # Separate file simulates Traccar Client uploading 5 buffered fixes 2-10 min old
            # (with out-of-order timestamps: -10m, -6m, -8m, -4m, -2m) right NOW
            burst_file = os.path.join(tmp_dir, "burst_latest_gps.json")
            buffered_offsets_sec = [600.0, 360.0, 480.0, 240.0, 120.0]
            burst_cues = []
            for idx_off, age_sec in enumerate(buffered_offsets_sec):
                pt_lat, pt_lon, _t, spd, brg = track[min(len(track) - 1, (idx_off + 1) * 35)]
                raw_pkt = {
                    "location": {
                        "timestamp": datetime.fromtimestamp(base_now - age_sec, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "coords": {"latitude": pt_lat, "longitude": pt_lon, "accuracy": 4.0, "speed": spd, "heading": brg},
                    }
                }
                parsed = parse_gps_payload(raw_pkt)
                saved = save_latest_gps(parsed, filename=burst_file)
                if age_sec == 480.0:
                    # -8m arrived AFTER -6m -> must be ignored as out-of-order
                    assert saved is False
                loc = get_current_location(filename=burst_file)
                assert loc is not None and loc.age >= 115.0
                valid, _err = ro.validate_gps_fix(loc)
                assert valid is False
                evs = nav.update(loc, now=base_now, hazard_active=False)
                burst_cues.extend(evs)

            assert burst_cues == [], f"Buffered 2-10 min old fixes must NOT trigger nav cues: {burst_cues}"

            # Also test out-of-order rejection directly against the active nav's fresh state
            older_direct = parse_gps_payload({
                "location": {
                    "timestamp": datetime.fromtimestamp(base_now - 3.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "coords": {"latitude": track[150][0], "longitude": track[150][1], "accuracy": 4.0, "speed": 1.2, "heading": 90.0},
                }
            })
            # save_latest_gps against gps_file (whose newest accepted fix is base_now - 5s): first push fresh base_now, then -3s
            fresh_lat, fresh_lon, _ft, fspd, fbrg = track[40]
            fresh_pkt = parse_gps_payload({
                "location": {
                    "timestamp": datetime.fromtimestamp(base_now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "coords": {"latitude": fresh_lat, "longitude": fresh_lon, "accuracy": 4.0, "speed": fspd, "heading": fbrg},
                }
            })
            assert save_latest_gps(fresh_pkt, filename=gps_file) is True
            # Out-of-order older fix (-3s) arriving after fresh (0s) must be ignored
            assert save_latest_gps(older_direct, filename=gps_file) is False

            fresh_loc = get_current_location(filename=gps_file)
            assert fresh_loc is not None and fresh_loc.age < 5.0
            assert ro.validate_gps_fix(fresh_loc)[0] is True
            fresh_evs = nav.update(fresh_loc, now=base_now + 25.0, hazard_active=False)
            assert len(fresh_evs) == 1 and "Continue straight." in fresh_evs[0][1], (NavCls.__name__, fresh_evs)
        finally:
            nav.stop()
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_pending_route_starts_on_first_good_fix_and_times_out():
    """
    1) Route requested without a valid GPS fix says 'Waiting for GPS.' once, stays pending up
       to 60 s, and auto-starts when the first valid <= 30 m fix arrives.
    2) If 60 s pass without a valid fix, it times out with 'GPS signal too weak. Move to open sky and try again.'
    """
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    mg_lat, mg_lon = ro.main_gate
    for NavCls in (TurnByTurnNavigator, CoreTurnByTurnNavigator):
        tmp_dir = tempfile.mkdtemp(prefix="nav_pending_")
        try:
            nav = NavCls(
                ro,
                destinations_path=str(PROJECT_ROOT / "destinations.json"),
                log_path=os.path.join(tmp_dir, "nav_log.csv"),
                unmatched_log_path=os.path.join(tmp_dir, "unmatched.csv"),
            )
            # Case A: request with no fix (then poor 50m fix), then first good 28m fix at t+15s
            handled, msgs = nav.handle_command("take me to dining hall", loc=None, now=100.0)
            assert handled and msgs == ["Waiting for GPS."]
            assert not nav.active and nav.pending_route is not None

            poor_fix = make_fix(mg_lat, mg_lon, t_sec=0, speed=0.0, bearing=0.0)
            poor_fix[0]["accuracy"] = 50.0
            assert nav.update(poor_fix, now=110.0) == []
            assert not nav.active and nav.pending_route is not None

            good_start = make_fix(mg_lat, mg_lon, t_sec=0, speed=0.0, bearing=86.0)
            good_start[0]["accuracy"] = 28.0  # <= 30 m start limit (even though > 25 m turn limit)
            evs = nav.update(good_start, now=115.0)
            assert nav.active and nav.pending_route is None
            assert len(evs) >= 1 and all(et == "start" for et, _, _ in evs) and evs[0][1].startswith("Dining Hall.")
            nav.stop()

            # Case B: 60 s timeout with no valid fix
            handled2, msgs2 = nav.handle_command("take me to dining hall", loc=None, now=200.0)
            assert handled2 and msgs2 == ["Waiting for GPS."] and nav.pending_route is not None
            assert nav.update(None, now=259.0) == [] and nav.pending_route is not None
            timeout_evs = nav.update(None, now=260.0)
            assert timeout_evs == [("instruction", "GPS signal too weak. Move to open sky and try again.", False)]
            assert not nav.active and nav.pending_route is None
        finally:
            nav.stop()
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_geofence_distance_message_and_accuracy_limits():
    """Outside geofence announces approximate distance; start allows 30 m and turn cues require <= 25 m."""
    import config_manager

    cfg = config_manager.load_config(str(PROJECT_ROOT / "config.json"))
    assert cfg.get("gps_max_accuracy_m") == 25.0
    assert cfg.get("gps_start_max_accuracy_m") == 30.0

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    tmp_dir = tempfile.mkdtemp(prefix="nav_geofence_dist_")
    try:
        nav = TurnByTurnNavigator(
            ro,
            destinations_path=str(PROJECT_ROOT / "destinations.json"),
            log_path=os.path.join(tmp_dir, "nav_log.csv"),
            unmatched_log_path=os.path.join(tmp_dir, "unmatched.csv"),
        )
        # 50 m outside boundary around Tumkur Railway Station (~4 km) -> distance message
        out_loc = make_fix(13.3323, 77.1084, t_sec=0)
        handled, msgs = nav.handle_command("take me to dining hall", loc=out_loc, now=0.0)
        assert handled and not nav.active
        assert msgs[0].startswith("You are about ") and msgs[0].endswith("metres outside Siddaganga Mutt."), msgs

        # Reset recent 5m fix from out_loc before testing standalone 28m start accuracy threshold
        ro.stop_navigation()
        mg_lat, mg_lon = ro.main_gate
        fix_28m = make_fix(mg_lat, mg_lon, t_sec=0)
        fix_28m[0]["accuracy"] = 28.0
        assert ro.validate_gps_fix(fix_28m, for_start=True)[0] is True
        assert ro.validate_gps_fix(fix_28m, for_start=False)[0] is False
    finally:
        nav.stop()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_quantized_start_no_stationary_restart_and_clock_orientation():
    """
    Verify:
      1a. Nearly stationary GPS wander at start NEVER repeats 'Starting.' 5 times; only live cue repeats once.
      1b. Step counts in start/walk text match quantized NAV_STEP_VALUES (e.g. 245 -> 240).
      3. Start orientation prompts Turn left/right/around, beeps within +-20 deg, then 'Walk straight, N steps...'.
      4. Clock-face pre-turn + turn align beep + 'Bear left.'/'Bear right.' after 3s >30deg drift + clock 'where am i'/'how far'.
    """
    from turn_by_turn_core import quantize_nav_steps

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    tmp_dir = tempfile.mkdtemp(prefix="nav_orient_clock_")
    try:
        nav = TurnByTurnNavigator(
            ro,
            step_length=0.75,
            destinations_path=str(PROJECT_ROOT / "destinations.json"),
            log_path=os.path.join(tmp_dir, "nav_log.csv"),
            unmatched_log_path=os.path.join(tmp_dir, "unmatched.csv"),
        )
        mg_lat, mg_lon = ro.main_gate
        first_details = ro.calculate_route_details(mg_lat, mg_lon, "DINING HALL", step_length=0.75, spoken_name="Dining Hall")
        seg0_brg = first_details["segments"][0]["entry_bearing"]

        # Start facing 180 deg opposite first segment
        opp_hdg = (seg0_brg + 180.0) % 360.0
        start_loc = make_fix(mg_lat, mg_lon, t_sec=0, speed=0.0, bearing=opp_hdg)
        handled, msgs = nav.handle_command("take me to dining hall", loc=start_loc, now=0.0, heading=opp_hdg)
        assert handled and nav.active
        assert msgs[0].endswith("Starting.")
        assert msgs[1] == "Turn around."
        # Step count in start message must already be quantized
        num_in_start = int(msgs[0].split(". ")[1].split()[0])
        assert num_in_start == quantize_nav_steps(num_in_start)

        # Stationary with 2.5m GPS wander for 90s -> "Starting." must NEVER repeat!
        spoken_stationary = list(msgs)
        for sec in range(1, 90):
            dn = 2.5 if (sec % 2 == 0) else -2.5
            w_lat, w_lon = offset_lat_lon(mg_lat, mg_lon, north_m=dn, east_m=0.0)
            evs = nav.update(make_fix(w_lat, w_lon, sec, speed=0.0, bearing=opp_hdg), now=float(sec), heading=opp_hdg)
            spoken_stationary.extend(txt for _et, txt, _an in evs if txt)
        assert sum(1 for t in spoken_stationary if "Starting." in t) == 1

        # Turn to face seg0_brg within +-20 deg -> align_beep + "Walk straight, N steps..."
        aligned_evs = nav.update(make_fix(mg_lat, mg_lon, 91, speed=0.0, bearing=seg0_brg), now=91.0, heading=(seg0_brg + 10.0) % 360.0)
        assert any(et == "align_beep" for et, _, _ in aligned_evs)
        assert any(txt.startswith("Walk straight,") for _, txt, _ in aligned_evs)

        # Drift > 30 deg right for 3 s mid-segment -> "Bear left."
        p0_lat, p0_lon = first_details["polyline_coords"][0]
        p1_lat, p1_lon = first_details["polyline_coords"][min(1, len(first_details["polyline_coords"]) - 1)]
        mid_lat = p0_lat + 0.3 * (p1_lat - p0_lat)
        mid_lon = p0_lon + 0.3 * (p1_lon - p0_lon)
        drifted_hdg = (seg0_brg + 45.0) % 360.0
        nav.last_nav_speak_time = 91.0
        for dt in (95.0, 96.5, 98.5):
            d_evs = nav.update(make_fix(mid_lat, mid_lon, int(dt), speed=1.2, bearing=drifted_hdg), now=dt, heading=drifted_hdg)
            if dt < 98.0:
                assert not any("Bear " in txt for _, txt, _ in d_evs)
        assert any(txt == "Bear left." for _, txt, _ in d_evs), d_evs

        # "where am i" and "how far" report clock-face direction + quantized steps
        h_wai, wai_msgs = nav.handle_command("where am i", loc=make_fix(mg_lat, mg_lon, 100, speed=0.0, bearing=seg0_brg), now=100.0, heading=seg0_brg)
        assert h_wai and "o'clock" in wai_msgs[0] and "steps from" in wai_msgs[0], wai_msgs
        h_hf, hf_msgs = nav.handle_command("how far", loc=make_fix(mg_lat, mg_lon, 101, speed=0.0, bearing=seg0_brg), now=101.0, heading=seg0_brg)
        assert h_hf and "o'clock" in hf_msgs[0] and "Dining Hall is at" in hf_msgs[0], hf_msgs
    finally:
        nav.stop()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_commands_aliases_and_disambiguation()
    test_manoeuvre_classification_and_heading_and_stationary()
    test_recorded_track_main_gate_to_dining_hall_and_hazard()
    test_off_route_recalculation()
    test_water_tank_kalyani_stops_at_road_no_open_ground_leg()
    test_nav_logger_rotation_retention_and_session_id()
    test_route_length_consistency_last_leg_and_arrival()
    test_gadduge_fuzzy_match_specific_vs_ambiguous()
    test_buffered_stale_and_out_of_order_burst()
    test_pending_route_starts_on_first_good_fix_and_times_out()
    test_geofence_distance_message_and_accuracy_limits()
    print("\nALL TURN-BY-TURN NAVIGATION TESTS PASSED!")
