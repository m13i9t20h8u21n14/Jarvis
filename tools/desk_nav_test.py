"""
Desk campus navigation harness running real TurnByTurnNavigator + RouteOptimizer
+ real gps_receiver.py (http://localhost:8081 -> latest_gps.json) + TTS cache check,
with no camera, YOLO, or microphone required.
"""

import csv
import io
import os
import re
import sys
import tempfile
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
from config_manager import get_nav_tuning
import gps_receiver
from gps_receiver import get_current_location, start_gps_server
from route_optimizer import MAX_FIX_ACCURACY_M, MAX_FIX_AGE_SEC, RouteOptimizer
from tools.adb_gps_bridge import check_phone_clock_skew
from tools.simulate_walk import post_traccar_fix, run_simulation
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
    gps_filename=None,
    seed=42,
):
    """
    Run one simulated walk through HTTP POST -> 127.0.0.1:8081 -> gps_filename -> get_current_location()
    -> navigator.handle_command + navigator.update().
    """
    nav.stop()
    nav.current_heading = None
    gps_file = gps_filename or gps_receiver.GPS_FILENAME
    if os.path.exists(gps_file):
        try:
            os.remove(gps_file)
        except OSError:
            pass

    base_epoch = time.time()
    cues = []
    cache_hits = []
    cache_misses = []
    started = [False]
    geofence_stopped_after_2_outside = [True]
    checks = {
        "stale_seen": False,
        "stale_err": None,
        "wrong_cue_while_stale": False,
        "recovered": False,
        "burst_cues": 0,
        "burst_accepted": 0,
        "future_ignored": False,
        "premature_arrival": False,
        "start_errors": [],
    }
    outside_fix_count = [0]

    def _emit_spoken(ev_type, msg, sim_t, dist_left_m):
        cues.append({
            "sim_t": round(sim_t, 1),
            "ev_type": ev_type,
            "text": msg,
            "dist_left_m": round(dist_left_m, 1),
        })
        if ev_type != "align_beep":
            h, m = _check_tts_cache_fragments(msg)
            cache_hits.extend(h)
            cache_misses.extend(m)
        print(f"  [TTS t={sim_t:5.1f}s dist={dist_left_m:5.1f}m {ev_type:13s}] {msg}", flush=True)

    def on_pause(_idx, ev, sim_now):
        print(f"  [Gap] Waiting {ev['pause_s']:.1f}s with no new fixes...", flush=True)
        stale_loc = get_current_location(gps_file)
        valid_stale, stale_err = ro.validate_gps_fix(stale_loc)
        checks["stale_seen"] = (not valid_stale) and (stale_err == "Waiting for location.")
        checks["stale_err"] = stale_err
        ev_during_stale = nav.update(stale_loc, now=sim_now, hazard_active=False)
        if ev_during_stale:
            checks["wrong_cue_while_stale"] = True
        print(f"  [Gap check] valid={valid_stale} err={stale_err!r} events_while_stale={ev_during_stale}", flush=True)

    def on_fix(idx, ev, dist_left_m, sim_epoch):
        resp_status = (ev.get("last_post_resp") or {}).get("status")
        if ev["phase"] in ("buffered_burst", "usb_buffered_burst"):
            if resp_status == "success":
                checks["burst_accepted"] += 1
        elif ev["phase"] == "future_fix":
            checks["future_ignored"] = (resp_status == "ignored")

        loc = get_current_location(gps_file)
        if loc is None:
            if not started[0] and ev["phase"] == "clock_skew_behind":
                route_target, route_payload = assistant.route_user_command(dest_cmd, nav, loc=None)
                checks["start_errors"].extend(route_payload)
            return True

        now_ts = sim_epoch

        if not started[0]:
            route_target, route_payload = assistant.route_user_command(
                dest_cmd,
                nav,
                loc=loc,
                heading=ev.get("compass_heading"),
            )
            assert route_target == "nav", f"Expected nav routing for {dest_cmd!r}, got {route_target}"
            for msg in route_payload:
                _emit_spoken("start", msg, ev["sim_t"], dist_left_m)
                if not nav.active and getattr(nav, "pending_confirmation", None) is None:
                    checks["start_errors"].append(msg)
            if getattr(nav, "pending_confirmation", None) is not None:
                route_target, confirm_payload = assistant.route_user_command(
                    "yes",
                    nav,
                    loc=loc,
                    heading=ev.get("compass_heading"),
                )
                assert route_target == "nav"
                for msg in confirm_payload:
                    _emit_spoken("start", msg, ev["sim_t"], dist_left_m)
            if nav.active:
                started[0] = True
            return True

        events = nav.update(loc, now=now_ts, hazard_active=False, heading=ev.get("compass_heading"))
        for ev_type, msg, _allow_net in events:
            _emit_spoken(ev_type, msg if ev_type != "align_beep" else "[ALIGN BEEP]", ev["sim_t"], dist_left_m)
            if ev["phase"] in ("buffered_burst", "usb_buffered_burst"):
                checks["burst_cues"] += 1
            if ev["phase"] == "future_fix" and ev_type == "arrival":
                checks["premature_arrival"] = True
            if ev["phase"] in ("resume_after_dropout", "post_dropout", "post_reconnect") and nav.ro.validate_gps_fix(loc)[0]:
                checks["recovered"] = True

        if scenario == "geofence_exit":
            if ev["phase"] == "outside_transient":
                outside_fix_count[0] += 1
                if not nav.active:
                    geofence_stopped_after_2_outside[0] = False
            elif ev["phase"] == "back_inside":
                if not nav.active:
                    geofence_stopped_after_2_outside[0] = False

        if not nav.active and scenario not in ("gps_jitter", "clock_skew"):
            if scenario in ("happy_path", "off_route", "buffered_burst", "usb_reconnect", "future_fix", "wrong_way_start", "heading_drift"):
                return False
        return True

    details, _events = run_simulation(
        dest=dest_query,
        start="Main Gate",
        speed=1.2,
        noise_m=noise_m,
        accuracy=accuracy,
        scenario=scenario,
        fast=fast,
        url=f"http://127.0.0.1:{port}",
        seed=seed,
        on_fix_sent=on_fix,
        base_epoch=base_epoch,
        on_pause=on_pause,
    )
    return details, cues, cache_hits, cache_misses, geofence_stopped_after_2_outside[0], checks


def run_all_scenarios():
    # Use an isolated temporary GPS file so any live USB phone bridge on 8081
    # writing latest_gps.json does not race with deterministic desk scenarios.
    test_gps_file = os.path.join(tempfile.gettempdir(), f"desk_nav_gps_{os.getpid()}.json")
    if os.path.exists(test_gps_file):
        try:
            os.remove(test_gps_file)
        except OSError:
            pass

    server = start_gps_server(port=0, filename=test_gps_file, print_urls=False)
    test_port = server.server_address[1]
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
            details, cues, hits, misses, _, _ = run_walk_scenario(ro, nav, cmd, q_name, scenario="happy_path", fast=True, seed=10 + idx, port=test_port, gps_filename=test_gps_file)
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
        _det, cues2, h2, m2, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="off_route", fast=True, seed=21, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h2)
        all_tts_misses.extend(m2)
        recalc_count = sum(1 for c in cues2 if c["ev_type"] == "recalculating")
        arrived2 = any(c["ev_type"] == "arrival" for c in cues2)
        ok2 = (recalc_count == 1) and arrived2 and (not nav.active)
        results.append(("2. off_route", "PASS" if ok2 else "FAIL", f"recalcs={recalc_count}, resumed & arrived={arrived2}"))

        # 3. gps_jitter
        print("\n=== Scenario 3: gps_jitter ===")
        _det, cues3, h3, m3, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="gps_jitter", noise_m=15.0, fast=True, seed=31, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h3)
        all_tts_misses.extend(m3)
        recalcs3 = sum(1 for c in cues3 if c["ev_type"] == "recalculating")
        cue_texts3 = [c["text"] for c in cues3 if c["ev_type"] != "start"]
        ok3 = (recalcs3 == 0) and (len(cue_texts3) == 0)
        results.append(("3. gps_jitter", "PASS" if ok3 else "FAIL", f"accuracy 40-100m rejected; recalcs={recalcs3}, bogus_cues={len(cue_texts3)}"))

        # 4. geofence_exit
        print("\n=== Scenario 4: geofence_exit ===")
        _det, cues4, h4, m4, stayed_active_under_3, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="geofence_exit", fast=True, seed=41, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h4)
        all_tts_misses.extend(m4)
        left_msg = any("left Siddaganga Mutt" in c["text"] for c in cues4)
        ok4 = stayed_active_under_3 and left_msg and (not nav.active)
        results.append(("4. geofence_exit", "PASS" if ok4 else "FAIL", f"active_at_2_outside={stayed_active_under_3}, stopped_on_3rd={left_msg}"))

        # 5. gps_dropout
        print("\n=== Scenario 5: gps_dropout ===")
        _det, cues5, h5, m5, _, dcheck = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="gps_dropout", fast=True, seed=51, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h5)
        all_tts_misses.extend(m5)
        arrived5 = any(c["ev_type"] == "arrival" for c in cues5)
        ok5 = dcheck["stale_seen"] and (not dcheck["wrong_cue_while_stale"]) and dcheck["recovered"] and arrived5
        results.append(("5. gps_dropout", "PASS" if ok5 else "FAIL", f"stale_rejected={dcheck['stale_seen']}, bogus_stale_cues={dcheck['wrong_cue_while_stale']}, recovered_arrived={arrived5}"))

        # 6. fuzzy_dest
        print("\n=== Scenario 6: fuzzy_dest ===")
        nav.stop()
        if os.path.exists(test_gps_file):
            try:
                os.remove(test_gps_file)
            except OSError:
                pass
        mg_lat, mg_lon = ro.main_gate
        post_traccar_fix(
            f"http://127.0.0.1:{test_port}",
            mg_lat,
            mg_lon,
            8.0,
            0.0,
            0.0,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        )
        loc_mg = get_current_location(test_gps_file)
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
            if getattr(nav, "pending_confirmation", None) is not None and "Say yes or no." in (payload[0] if payload else ""):
                all_tts_hits_c, all_tts_misses_c = _check_tts_cache_fragments(payload[0])
                all_tts_hits.extend(all_tts_hits_c)
                all_tts_misses.extend(all_tts_misses_c)
                rt, payload = assistant.route_user_command("yes", nav, loc=loc_mg)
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

        # 7. tts_cache (moved check later? No — also run scenarios 8-12 and include their TTS hits/misses!)
        # 8. buffered_burst
        print("\n=== Scenario 8: buffered_burst ===")
        _det8, cues8, h8, m8, _, chk8 = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="buffered_burst", fast=True, seed=81, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h8)
        all_tts_misses.extend(m8)
        arrived8 = any(c["ev_type"] == "arrival" for c in cues8)
        ok8 = (chk8["burst_cues"] == 0) and (chk8["burst_accepted"] == 0) and arrived8 and (not nav.active)
        results.append(("8. buffered_burst", "PASS" if ok8 else "FAIL", f"old_accepted={chk8['burst_accepted']}/10, burst_cues={chk8['burst_cues']}, arrived={arrived8}"))

        # 9. usb_reconnect
        print("\n=== Scenario 9: usb_reconnect ===")
        _det9, cues9, h9, m9, _, chk9 = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="usb_reconnect", fast=True, seed=91, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h9)
        all_tts_misses.extend(m9)
        arrived9 = any(c["ev_type"] == "arrival" for c in cues9)
        ok9 = (
            chk9["stale_seen"]
            and (not chk9["wrong_cue_while_stale"])
            and (chk9["burst_cues"] == 0)
            and chk9["recovered"]
            and arrived9
            and (not nav.active)
        )
        results.append((
            "9. usb_reconnect",
            "PASS" if ok9 else "FAIL",
            f"gap_waiting={chk9['stale_seen']}, burst_cues={chk9['burst_cues']}, recovered={chk9['recovered']}, arrived={arrived9}",
        ))

        # 10. future_fix
        print("\n=== Scenario 10: future_fix ===")
        _det10, cues10, h10, m10, _, chk10 = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="future_fix", fast=True, seed=101, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h10)
        all_tts_misses.extend(m10)
        arrived10 = any(c["ev_type"] == "arrival" for c in cues10)
        ok10 = chk10["future_ignored"] and (not chk10["premature_arrival"]) and arrived10 and (not nav.active)
        results.append(("10. future_fix", "PASS" if ok10 else "FAIL", f"future_rejected={chk10['future_ignored']}, premature_arrival={chk10['premature_arrival']}, arrived={arrived10}"))

        # 11. clock_skew (phone clock 30s behind)
        print("\n=== Scenario 11: clock_skew ===")
        skew_buf = io.StringIO()
        now_t = time.time()
        with mock.patch("tools.adb_gps_bridge.time.time", side_effect=[now_t, now_t]), \
             mock.patch("tools.adb_gps_bridge.subprocess.run", return_value=mock.MagicMock(returncode=0, stdout=f"{int(now_t) - 30}\n", stderr="")), \
             redirect_stdout(skew_buf):
            delta_s = check_phone_clock_skew("adb.exe", "SIM", max_skew_sec=5.0)
        skew_out = skew_buf.getvalue().strip()
        print(f"  {skew_out}")
        _det11, cues11, h11, m11, _, chk11 = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="clock_skew", fast=True, seed=111, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h11)
        all_tts_misses.extend(m11)
        warned_skew = (delta_s is not None and abs(delta_s) > 5.0 and "WARNING" in skew_out)
        rejected_skew = bool(chk11["start_errors"]) and all(m in ("Waiting for location.", "Waiting for GPS.") for m in chk11["start_errors"]) and (not nav.active)
        ok11 = warned_skew and rejected_skew
        results.append(("11. clock_skew", "PASS" if ok11 else "FAIL", f"delta={delta_s:.1f}s warned={warned_skew}, nav_reply={chk11['start_errors'][:1]}"))

        # 12. kalyani_safety
        print("\n=== Scenario 12: kalyani_safety ===")
        tuning = get_nav_tuning()
        has_water_cfg = ("water_caution_radius_m" in tuning) and (tuning["water_caution_radius_m"] == 25.0)
        k_cues = kalyani_happy_cues[2] if kalyani_happy_cues else []
        early_cue = next((c for c in k_cues if "Water tank ahead in about 20 steps, slow down." in c["text"]), None)
        stop_cue = next((c for c in k_cues if "Caution: water tank ahead. Stop here." in c["text"]), None)
        ok12 = has_water_cfg and (early_cue is not None) and (stop_cue is not None) and (stop_cue["dist_left_m"] <= 25.0)
        results.append((
            "12. kalyani_safety",
            "PASS" if ok12 else "NOT READY",
            f"water_radius={tuning.get('water_caution_radius_m')}m, early@dist={early_cue['dist_left_m'] if early_cue else None}m, stop@dist={stop_cue['dist_left_m'] if stop_cue else None}m",
        ))

        # 13. wrong_way_start
        print("\n=== Scenario 13: wrong_way_start ===")
        _det13, cues13, h13, m13, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="wrong_way_start", fast=True, seed=131, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h13)
        all_tts_misses.extend(m13)
        texts13 = [c["text"] for c in cues13]
        has_turn_around = any(t == "Turn around." for t in texts13)
        has_beep13 = any(c["ev_type"] == "align_beep" for c in cues13)
        has_walk13 = any(t.startswith("Walk straight,") for t in texts13)
        arrived13 = any(c["ev_type"] == "arrival" for c in cues13)
        ok13 = has_turn_around and has_beep13 and has_walk13 and arrived13 and (not nav.active)
        results.append(("13. wrong_way_start", "PASS" if ok13 else "FAIL", f"turn_around={has_turn_around}, beep={has_beep13}, walk_straight={has_walk13}, arrived={arrived13}"))

        # 14. heading_drift
        print("\n=== Scenario 14: heading_drift ===")
        _det14, cues14, h14, m14, _, _ = run_walk_scenario(ro, nav, "take me to dining hall", "Dining Hall", scenario="heading_drift", fast=True, seed=141, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h14)
        all_tts_misses.extend(m14)
        texts14 = [c["text"] for c in cues14]
        has_bear = any(t in ("Bear left.", "Bear right.") for t in texts14)
        has_clock = any("o'clock." in t for t in texts14)
        has_beep14 = any(c["ev_type"] == "align_beep" for c in cues14)
        arrived14 = any(c["ev_type"] == "arrival" for c in cues14)
        ok14 = has_bear and has_clock and has_beep14 and arrived14 and (not nav.active)
        results.append(("14. heading_drift", "PASS" if ok14 else "FAIL", f"bear={has_bear}, clock_turn={has_clock}, turn_beep={has_beep14}, arrived={arrived14}"))

        # 15. stationary_start
        print("\n=== Scenario 15: stationary_start ===")
        _det15, cues15, h15, m15, _, _ = run_walk_scenario(ro, nav, "take me to library", "City Central Library", scenario="stationary_start", fast=True, seed=151, port=test_port, gps_filename=test_gps_file)
        all_tts_hits.extend(h15)
        all_tts_misses.extend(m15)
        texts15 = [c["text"] for c in cues15]
        starting_count = sum(1 for t in texts15 if t.endswith("Starting."))
        ok15 = (starting_count == 1)
        results.append(("15. stationary_start", "PASS" if ok15 else "FAIL", f"starting_count={starting_count} (expected 1), cues={texts15}"))

        # 7. tts_cache (aggregate across all scenarios)
        unique_misses = sorted(set(all_tts_misses))
        ok7 = (len(all_tts_hits) > 0) and (len(unique_misses) == 0)
        # Insert 7 right after 6 so table is ordered 1..15
        results.insert(6, (
            "7. tts_cache",
            "PASS" if ok7 else "FAIL",
            f"cache_hits={len(all_tts_hits)}, cache_misses={len(unique_misses)} ({unique_misses})",
        ))

        print("\n================ DESK NAVIGATION SCENARIO REPORT (1-15) ================")
        for name, status, reason in results:
            print(f"{name:18s} | {status:9s} | {reason}")

        print(
            f"\n[Config] arrival_radius_meters={tuning['arrival_radius_m']}, "
            f"turn_now_distance_meters={tuning['turn_now_distance_m']}, "
            f"water_caution_radius_meters={tuning['water_caution_radius_m']}, "
            f"max_fix_accuracy_m={MAX_FIX_ACCURACY_M}, max_fix_age_sec={MAX_FIX_AGE_SEC}"
        )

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
        if os.path.exists(test_gps_file):
            try:
                os.remove(test_gps_file)
            except OSError:
                pass


if __name__ == "__main__":
    run_all_scenarios()
