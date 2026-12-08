"""
Desk campus navigation harness running real TurnByTurnNavigator + RouteOptimizer
+ real gps_receiver.py (http://localhost:8081 -> latest_gps.json) + TTS cache check,
with no camera, YOLO, or microphone required.
"""

import csv
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
from gps_receiver import GPS_FILENAME, get_current_location, start_gps_server
from route_optimizer import RouteOptimizer
from tools.simulate_walk import _resample_polyline_1hz, post_traccar_fix, run_simulation
from turn_by_turn_core import NAV_LOG_HEADERS, TurnByTurnNavigator, haversine_m


def _parse_phone_epoch(phone_time_str):
    if not phone_time_str:
        return None
    try:
        dt = datetime.fromisoformat(str(phone_time_str).replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return None


def _check_tts_cache_fragments(text):
    """
    Reproduce assistant.speak(..., allow_network=False, priority=PRIORITY_NAV) caching path
    without opening audio output hardware, returning (hits, misses).
    """
    hits = []
    misses = []
    full_norm = " ".join(str(text or "").strip().split())
    if not full_norm:
        return hits, misses

    full_path = assistant.get_tts_cache_path(full_norm)
    if os.path.exists(full_path) and os.path.getsize(full_path) > 0:
        hits.append(full_norm)
        return hits, misses

    sentences = re.split(r"(?<=[.!?]) +", full_norm)
    for sent in sentences:
        if not sent.strip():
            continue
        for frag in assistant.decompose_tts_fragments(sent):
            p = assistant.get_tts_cache_path(frag)
            if os.path.exists(p) and os.path.getsize(p) > 0:
                hits.append(frag)
            else:
                misses.append(frag)
    return hits, misses


def run_walk_scenario(
    ro,
    nav,
    dest_cmd,
    dest_query,
    scenario="happy_path",
    noise_m=3.0,
    accuracy=8.0,
    fast=True,
    port=8081,
    seed=42,
    use_wall_age_check=False,
):
    """
    Run one simulated walk through HTTP POST -> latest_gps.json -> get_current_location()
    -> navigator.handle_command + navigator.update().
    """
    nav.stop()
    base_epoch = time.time()
    cues = []
    cache_hits = []
    cache_misses = []
    started = [False]
    finished = [False]
    geofence_stopped_after_2_outside = [True]
    dropout_checks = {"stale_seen": False, "wrong_cue_while_stale": False, "recovered": False}
    outside_fix_count = [0]

    def _emit_spoken(ev_type, msg, sim_t, dist_left_m):
        cues.append({
            "sim_t": round(sim_t, 1),
            "ev_type": ev_type,
            "text": msg,
            "dist_left_m": round(dist_left_m, 1),
        })
        h, m = _check_tts_cache_fragments(msg)
        cache_hits.extend(h)
        cache_misses.extend(m)
        print(f"  [TTS t={sim_t:5.1f}s dist={dist_left_m:5.1f}m {ev_type:13s}] {msg}", flush=True)

    # First post initial fix OR wait for callback on fix 0 to send voice command through route_user_command
    def on_fix(idx, ev, dist_left_m, fix_epoch):
        # Verify dropout handling cleanly before post-dropout fix triggers update
        if ev["phase"] == "resume_after_dropout":
            # Poll right BEFORE posting? No, on_fix runs right after post_traccar_fix; check stale logic right inside pause?
            pass

        loc = get_current_location()
        if loc is None:
            return True

        now_ts = _parse_phone_epoch(loc.phone_time) or fix_epoch

        if not started[0]:
            route_target, route_payload = assistant.route_user_command(dest_cmd, nav, loc=loc)
            assert route_target == "nav", f"Expected nav routing for {dest_cmd!r}, got {route_target}"
            for msg in route_payload:
                _emit_spoken("start", msg, ev["sim_t"], dist_left_m)
            started[0] = True
            return True

        events = nav.update(loc, now=now_ts, hazard_active=False)
        for ev_type, msg, _allow_net in events:
            _emit_spoken(ev_type, msg, ev["sim_t"], dist_left_m)
            if ev["phase"] == "resume_after_dropout" or ev["phase"] == "post_dropout":
                dropout_checks["recovered"] = True

        if scenario == "geofence_exit":
            if ev["phase"] == "outside_transient":
                outside_fix_count[0] += 1
                if not nav.active:
                    geofence_stopped_after_2_outside[0] = False
            elif ev["phase"] == "back_inside":
                if not nav.active:
                    geofence_stopped_after_2_outside[0] = False

        if not nav.active and scenario not in ("gps_jitter",):
            finished[0] = True
            if scenario in ("happy_path", "off_route"):
                return False
        return True

    # For gps_dropout, run pre-dropout, pause > 10s checking get_current_location() expires, then resume
    if scenario == "gps_dropout":
        # Custom wrapper using run_simulation's points split at pause_s
        from tools.simulate_walk import build_scenario_fixes, post_traccar_fix
        mg = ro.main_gate
        details, events = build_scenario_fixes(
            ro, nav.destinations, mg, dest_query, speed_mps=1.2, noise_m=noise_m, accuracy_m=accuracy, scenario="gps_dropout", seed=seed
        )
        t_epoch0 = time.time()
        interval_s = 0.1 if fast else 1.0
        for idx, ev in enumerate(events):
            if ev["pause_s"] > 0:
                print(f"  [Dropout] Waiting {ev['pause_s']:.1f}s with no new fixes...", flush=True)
                time.sleep(ev["pause_s"])
                stale_loc = get_current_location()
                valid_stale, stale_err = ro.validate_gps_fix(stale_loc)
                dropout_checks["stale_seen"] = (not valid_stale) and (stale_err == "Waiting for location.")
                ev_during_stale = nav.update(stale_loc, now=t_epoch0 + ev["sim_t"], hazard_active=False)
                if ev_during_stale:
                    dropout_checks["wrong_cue_while_stale"] = True
                print(f"  [Dropout check] valid={valid_stale} err={stale_err!r} events_while_stale={ev_during_stale}", flush=True)

            fix_epoch = t_epoch0 + ev["sim_t"]
            ts_iso = datetime.fromtimestamp(fix_epoch, tz=__import__("datetime").timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            dist_left_m = haversine_m(ev["true_lat"], ev["true_lon"], details["target_lat"], details["target_lon"])
            post_traccar_fix(f"http://localhost:{port}", ev["lat"], ev["lon"], ev["accuracy"], ev["speed"], ev["bearing"], ts_iso)
            loc = get_current_location()
            now_ts = _parse_phone_epoch(loc.phone_time) or fix_epoch
            if not started[0]:
                route_target, route_payload = assistant.route_user_command(dest_cmd, nav, loc=loc)
                for msg in route_payload:
                    _emit_spoken("start", msg, ev["sim_t"], dist_left_m)
                started[0] = True
            else:
                nav_evs = nav.update(loc, now=now_ts, hazard_active=False)
                for ev_t, msg, _ in nav_evs:
                    _emit_spoken(ev_t, msg, ev["sim_t"], dist_left_m)
                if ev["phase"] in ("resume_after_dropout", "post_dropout") and nav.ro.validate_gps_fix(loc)[0]:
                    dropout_checks["recovered"] = True
            if idx + 1 < len(events):
                time.sleep(interval_s)
        return details, cues, cache_hits, cache_misses, geofence_stopped_after_2_outside[0], dropout_checks

    details, _events = run_simulation(
        dest=dest_query,
        start="Main Gate",
        speed=1.2,
        noise_m=noise_m,
        accuracy=accuracy,
        scenario=scenario,
        fast=fast,
        url=f"http://localhost:{port}",
        seed=seed,
        on_fix_sent=on_fix,
        base_epoch=base_epoch,
    )
    return details, cues, cache_hits, cache_misses, geofence_stopped_after_2_outside[0], dropout_checks


def run_all_scenarios():
    # Start clean HTTP GPS server -> writes real latest_gps.json
    if os.path.exists(GPS_FILENAME):
        try:
            os.remove(GPS_FILENAME)
        except OSError:
            pass

    server = start_gps_server(port=8081, filename=GPS_FILENAME, print_urls=False)
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    log_path = os.path.join("logs", "nav_log.csv")
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=log_path,
    )

    results = []
    sample_happy_cues = None
    kalyani_happy_cues = None
    all_tts_misses = []
    all_tts_hits = []

    try:
        # 1. happy_path: 3 destinations (near, far, Kalyani)
        print("\n=== Scenario 1: happy_path (Dining Hall [near], Guest House [far], Kalyani) ===")
        hp_ok = True
        hp_notes = []
        for idx, (cmd, q_name) in enumerate([
            ("take me to dining hall", "Dining Hall"),
            ("take me to guest house", "Guest House"),
            ("take me to kalyani", "Kalyani"),
        ]):
            print(f"\n-- happy_path ({q_name}) --")
            details, cues, hits, misses, _, _ = run_walk_scenario(ro, nav, cmd, q_name, scenario="happy_path", fast=True, seed=10 + idx)
            all_tts_hits.extend(hits)
            all_tts_misses.extend(misses)
            if idx == 1:
                sample_happy_cues = (q_name, details, cues)
            if q_name == "Kalyani":
                kalyani_happy_cues = (q_name, details, cues)

            texts = [c["text"] for c in cues]
            has_start = any("Starting." in t for t in texts)
            has_turn = any(t.startswith("In ") or " now." in t for t in texts)
            has_straight = any("Continue straight." in t for t in texts)
            has_last_leg = any("entrance" in t.lower() or "water tank" in t.lower() for t in texts)
            has_arrival = any("You have arrived" in t or "You are near" in t for t in texts)
            ended_clean = not nav.active

            if q_name == "Guest House":
                # Far destination (~550m) must trigger straight repeat + turns + last leg + arrival
                ok_one = has_start and has_turn and has_straight and has_last_leg and has_arrival and ended_clean
                hp_notes.append(f"{q_name}: road={details['road_distance_m']:.0f}m, cues={len(cues)}, straight={has_straight}, last_leg={has_last_leg}, arrival={has_arrival}")
            elif q_name == "Dining Hall":
                # Dining Hall road ~485m (turns + straight + entrance + arrival)
                ok_one = has_start and has_turn and has_last_leg and has_arrival and ended_clean
                hp_notes.append(f"{q_name}: road={details['road_distance_m']:.0f}m, cues={len(cues)}, last_leg={has_last_leg}, arrival={has_arrival}")
            else:
                # Kalyani: <40m early slow-down warning, 25m water tank caution and clean stop
                has_water_early = any("Water tank ahead in about 20 steps, slow down." in t for t in texts)
                ok_one = has_start and has_water_early and has_last_leg and has_arrival and ended_clean
                hp_notes.append(f"{q_name}: road={details['road_distance_m']:.0f}m, early_warn={has_water_early}, water_caution={has_arrival}, stopped={ended_clean}")
            hp_ok = hp_ok and ok_one
        results.append(("1. happy_path", "PASS" if hp_ok else "FAIL", "; ".join(hp_notes)))

        # 2. off_route
        print("\n=== Scenario 2: off_route ===")
        _det, cues2, h2, m2, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="off_route", fast=True, seed=21)
        all_tts_hits.extend(h2)
        all_tts_misses.extend(m2)
        recalc_count = sum(1 for c in cues2 if c["ev_type"] == "recalculating")
        arrived2 = any(c["ev_type"] == "arrival" for c in cues2)
        ok2 = (recalc_count == 1) and arrived2 and (not nav.active)
        results.append(("2. off_route", "PASS" if ok2 else "FAIL", f"recalcs={recalc_count}, resumed & arrived={arrived2}"))

        # 3. gps_jitter
        print("\n=== Scenario 3: gps_jitter ===")
        _det, cues3, h3, m3, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="gps_jitter", noise_m=15.0, fast=True, seed=31)
        all_tts_hits.extend(h3)
        all_tts_misses.extend(m3)
        recalcs3 = sum(1 for c in cues3 if c["ev_type"] == "recalculating")
        cue_texts3 = [c["text"] for c in cues3[1:]]
        ok3 = (recalcs3 == 0) and (len(cue_texts3) == 0)
        results.append(("3. gps_jitter", "PASS" if ok3 else "FAIL", f"accuracy 40-100m rejected; recalcs={recalcs3}, bogus_cues={len(cue_texts3)}"))

        # 4. geofence_exit
        print("\n=== Scenario 4: geofence_exit ===")
        _det, cues4, h4, m4, stayed_active_under_3, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="geofence_exit", fast=True, seed=41)
        all_tts_hits.extend(h4)
        all_tts_misses.extend(m4)
        left_msg = any("left Siddaganga Mutt" in c["text"] for c in cues4)
        ok4 = stayed_active_under_3 and left_msg and (not nav.active)
        results.append(("4. geofence_exit", "PASS" if ok4 else "FAIL", f"active_at_2_outside={stayed_active_under_3}, stopped_on_3rd={left_msg}"))

        # 5. gps_dropout
        print("\n=== Scenario 5: gps_dropout ===")
        _det, cues5, h5, m5, _, dcheck = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="gps_dropout", fast=True, seed=51)
        all_tts_hits.extend(h5)
        all_tts_misses.extend(m5)
        arrived5 = any(c["ev_type"] == "arrival" for c in cues5)
        ok5 = dcheck["stale_seen"] and (not dcheck["wrong_cue_while_stale"]) and dcheck["recovered"] and arrived5
        results.append(("5. gps_dropout", "PASS" if ok5 else "FAIL", f"stale_rejected={dcheck['stale_seen']}, bogus_stale_cues={dcheck['wrong_cue_while_stale']}, recovered_arrived={arrived5}"))

        # 6. fuzzy_dest
        print("\n=== Scenario 6: fuzzy_dest ===")
        nav.stop()
        mg_lat, mg_lon = ro.main_gate
        post_traccar_fix(
            "http://localhost:8081",
            mg_lat,
            mg_lon,
            8.0,
            0.0,
            0.0,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        loc_mg = get_current_location()
        fuzzy_cases = [
            ("take me to dinning hall", "Dining Hall."),
            ("take me to samudaya bhavan", "Samudaya Bhavana."),
            ("take me to shivakumar gaddugay", "Shivakumar Swamiji Gadduge."),
            ("take me to library", "City Central Library."),
            ("take me to gadduge", "Did you mean Shivakumar Swamiji Gadduge or Shri Atavi Shivayogi Gadduge?"),
            ("take me to atlantis moonbase", "I don't know that place."),
        ]
        fuzzy_ok = True
        matched_count = 0
        for fcmd, exp_prefix in fuzzy_cases:
            rt, payload = assistant.route_user_command(fcmd, nav, loc=loc_mg)
            nav.stop()
            got = payload[0] if payload else ""
            all_tts_hits_i, all_tts_misses_i = _check_tts_cache_fragments(got)
            all_tts_hits.extend(all_tts_hits_i)
            all_tts_misses.extend(all_tts_misses_i)
            matched = (rt == "nav") and got.startswith(exp_prefix)
            print(f"  [Fuzzy] {fcmd!r} -> {got!r} (ok={matched})")
            if matched:
                matched_count += 1
            else:
                fuzzy_ok = False
        results.append(("6. fuzzy_dest", "PASS" if fuzzy_ok else "FAIL", f"{matched_count}/{len(fuzzy_cases)} queries matched/disambiguated or returned 'not found' cleanly"))

        # 7. tts_cache
        unique_misses = sorted(set(all_tts_misses))
        ok7 = (len(all_tts_hits) > 0) and (len(unique_misses) == 0)
        results.append((
            "7. tts_cache",
            "PASS" if ok7 else "FAIL",
            f"cache_hits={len(all_tts_hits)}, cache_misses={len(unique_misses)} ({unique_misses})",
        ))

        print("\n================ DESK NAVIGATION SCENARIO REPORT ================")
        for name, status, reason in results:
            print(f"{name:18s} | {status:4s} | {reason}")

        if sample_happy_cues is not None:
            q_name, det, cues = sample_happy_cues
            print(f"\n--- Full Happy-Path Cue Timeline: Main Gate -> {q_name} (road={det['road_distance_m']:.1f}m) ---")
            for c in cues:
                print(f"  t={c['sim_t']:5.1f}s | dist_left={c['dist_left_m']:6.1f}m | [{c['ev_type']:13s}] {c['text']}")

        if kalyani_happy_cues is not None:
            q_name, det, cues = kalyani_happy_cues
            print(f"\n--- Full Happy-Path Cue Timeline: Main Gate -> {q_name} (road={det['road_distance_m']:.1f}m) ---")
            for c in cues:
                print(f"  t={c['sim_t']:5.1f}s | dist_left={c['dist_left_m']:6.1f}m | [{c['ev_type']:13s}] {c['text']}")

        # Verify logs/nav_log.csv
        with open(log_path, "r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        print(f"\n[Log Check] file='{log_path}' rows={len(rows)} header={rows[0]} sample_session_id={rows[1][-1] if len(rows) > 1 else 'N/A'}")
    finally:
        server.shutdown()


if __name__ == "__main__":
    run_all_scenarios()
