from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
from audio_beacon import (
    DEFAULT_BEACON_VOLUME,
    DUCKED_BEACON_VOLUME,
    AudioBeacon,
    compute_beacon_pan,
    compute_beacon_tick_interval,
    synthesize_stereo_tick_pcm,
)
from compass_heading import HeadingProvider
from route_optimizer import RouteOptimizer
from tools.simulate_walk import offset_lat_lon
from turn_by_turn_core import (
    PolylineProjector,
    TurnByTurnNavigator,
    bearing_deg,
    build_turn_events_from_segments,
    find_turn_landmark,
    format_landmark_ref,
)
from voice_engine import build_nav_command_grammar


def _make_fix(lat, lon, t_sec=0.0, acc=8.0, speed=1.2, bearing=90.0):
    epoch = time.time() - 1.0 + 0.001 * float(t_sec)
    ts_iso = datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    return (
        {
            "lat": float(lat),
            "lon": float(lon),
            "accuracy": float(acc),
            "speed": float(speed),
            "bearing": float(bearing),
            "phone_time": ts_iso,
            "received_at": float(epoch),
        },
        0.5,
    )


def test_audio_beacon_pan_cadence_ducking_and_hazard_priority():
    # 1. Straight ahead -> centered equal gain
    p_center = compute_beacon_pan(user_heading_deg=90.0, waypoint_bearing_deg=92.0)
    assert p_center["region"] == "center" and not p_center["behind"]
    assert abs(p_center["left_gain"] - p_center["right_gain"]) < 0.01

    # 2. Waypoint to the left (-90 deg) -> left_gain >> right_gain
    p_left = compute_beacon_pan(user_heading_deg=90.0, waypoint_bearing_deg=0.0)
    assert p_left["region"] == "left" and not p_left["behind"]
    assert p_left["left_gain"] > p_left["right_gain"]

    # 3. Waypoint to the right (+90 deg) -> right_gain >> left_gain
    p_right = compute_beacon_pan(user_heading_deg=90.0, waypoint_bearing_deg=180.0)
    assert p_right["region"] == "right" and not p_right["behind"]
    assert p_right["right_gain"] > p_right["left_gain"]

    # 4. Waypoint behind (180 deg) -> rear flag & lower-frequency pitch PCM
    p_behind = compute_beacon_pan(user_heading_deg=90.0, waypoint_bearing_deg=270.0)
    assert p_behind["region"] == "behind" and p_behind["behind"] is True
    pcm_front = synthesize_stereo_tick_pcm(0.7, 0.7, behind=False)
    pcm_rear = synthesize_stereo_tick_pcm(0.7, 0.7, behind=True)
    assert pcm_front.ndim == 2 and pcm_front.shape[1] == 2 and pcm_rear.dtype == np.int16

    # 5. Faster cadence within 20 m of a turn
    far_int = compute_beacon_tick_interval(45.0, active=True)
    near_int = compute_beacon_tick_interval(12.0, active=True)
    very_near_int = compute_beacon_tick_interval(2.0, active=True)
    assert very_near_int < near_int < far_int
    assert compute_beacon_tick_interval(5.0, active=False) is None

    # 6. Controller pauses on hazard, ducks during speech, stops when disabled/inactive
    beacon = AudioBeacon()
    beacon.update_state(
        active=True,
        enabled=True,
        user_heading=0.0,
        waypoint_bearing=90.0,
        dist_to_turn_m=15.0,
        hazard_active=False,
        speaking=False,
    )
    ev_normal = beacon.step(now_mono=10.0, play_audio=False)
    assert ev_normal is not None and ev_normal["region"] == "right"
    assert ev_normal["volume"] == DEFAULT_BEACON_VOLUME

    # Hazard pauses beacon completely
    beacon.update_state(
        active=True,
        enabled=True,
        user_heading=0.0,
        waypoint_bearing=90.0,
        dist_to_turn_m=15.0,
        hazard_active=True,
        speaking=True,
    )
    assert beacon.step(now_mono=12.0, play_audio=False) is None

    # Speaking (non-hazard) lowers volume
    beacon.update_state(
        active=True,
        enabled=True,
        user_heading=0.0,
        waypoint_bearing=90.0,
        dist_to_turn_m=15.0,
        hazard_active=False,
        speaking=True,
    )
    ev_duck = beacon.step(now_mono=12.5, play_audio=False)
    assert ev_duck is not None and ev_duck["volume"] == DUCKED_BEACON_VOLUME < DEFAULT_BEACON_VOLUME

    # Inactive (e.g. arrival) stops beacon
    beacon.update_state(active=False, enabled=True, user_heading=0.0, waypoint_bearing=90.0)
    assert beacon.step(now_mono=15.0, play_audio=False) is None


def test_landmark_selection_on_route_vs_off_route():
    # Straight north 60 m then turn east 50 m
    p0 = (13.3260, 77.1250)
    p1 = offset_lat_lon(p0[0], p0[1], north_m=60.0, east_m=0.0)
    p2 = offset_lat_lon(p1[0], p1[1], north_m=0.0, east_m=50.0)
    proj = PolylineProjector([p0, p1, p2])

    # On-route landmark 12 m before turn (west side, 10 m off centerline)
    lm_good_lat, lm_good_lon = offset_lat_lon(p1[0], p1[1], north_m=-12.0, east_m=-10.0)
    # Too far landmark (> 25 m from turn)
    lm_far_lat, lm_far_lon = offset_lat_lon(p1[0], p1[1], north_m=-30.0, east_m=-10.0)
    # Wrong-side unwalked branch landmark (south-west? No, past turn to the west off-route: progress < turn - 25 or xt > 25)
    lm_unwalked_lat, lm_unwalked_lon = offset_lat_lon(p1[0], p1[1], north_m=18.0, east_m=-15.0)

    lms = [
        {"spoken_name": "Chemistry Block", "landmark_ref": "the Chemistry Block", "lat": lm_far_lat, "lon": lm_far_lon},
        {"spoken_name": "Workshop", "landmark_ref": "the Workshop", "lat": lm_unwalked_lat, "lon": lm_unwalked_lon},
        {"spoken_name": "KC Library", "landmark_ref": "the KC Library", "lat": lm_good_lat, "lon": lm_good_lon},
    ]
    picked = find_turn_landmark(p1[0], p1[1], 60.0, proj, lms, exclude_names=["Computer Science Building"], max_dist_m=25.0)
    assert picked is not None and picked["spoken_name"] == "KC Library"

    # Excluded final destination is not used as "after ..." landmark
    assert find_turn_landmark(p1[0], p1[1], 60.0, proj, [lms[2]], exclude_names=["KC Library"], max_dist_m=25.0) is None


def test_fewer_instructions_bend_and_short_gap_turn_merging():
    def _seg(length_m, entry_b, exit_b=None, name="Unnamed"):
        eb = float(exit_b if exit_b is not None else entry_b)
        return {
            "length_m": float(length_m),
            "bearing": float(entry_b),
            "entry_bearing": float(entry_b),
            "exit_bearing": eb,
            "name": name,
            "from_coords": (13.3260, 77.1250),
            "to_coords": (13.3261, 77.1251),
        }

    # 1. Two consecutive small right bends (18 deg + 18 deg = 36 deg >= 30 deg) merge into ONE turn
    evs_merge_bends = build_turn_events_from_segments([
        _seg(40, 0.0),
        _seg(25, 18.0),
        _seg(40, 36.0),
    ])
    assert len(evs_merge_bends) == 1
    assert evs_merge_bends[0]["manoeuvre"] == "turn right"

    # 2. Zig-zag under 30 deg (+15 deg then -12 deg -> net +3 deg) emits ZERO turns
    evs_zigzag = build_turn_events_from_segments([
        _seg(40, 0.0),
        _seg(20, 15.0),
        _seg(40, 3.0),
    ])
    assert evs_zigzag == []

    # 3. Single bend under 30 deg (24 deg) NEVER announced
    assert build_turn_events_from_segments([_seg(40, 0.0), _seg(40, 24.0)]) == []

    # 4. Two sharp turns only 6 m apart (< 10 m): 0 -> 45 -> 95 merges into ONE right turn at 40 m
    evs_short_gap = build_turn_events_from_segments([
        _seg(40, 0.0),
        _seg(6, 45.0),
        _seg(40, 95.0, name="Library Path"),
    ])
    assert len(evs_short_gap) == 1
    assert evs_short_gap[0]["manoeuvre"] == "turn right"
    assert evs_short_gap[0]["dist_m"] == 40.0
    assert evs_short_gap[0]["onto_name"] == "Library Path"

    # 5. Quick 5 m offset chicane (0 -> +40 -> 0 -> net 0 deg < 30) merges out completely
    assert build_turn_events_from_segments([_seg(40, 0.0), _seg(5, 40.0), _seg(40, 0.0)]) == []


def test_callouts_rate_limit_no_turn_overlap_and_toggles(tmp_path):
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "college.osm"))
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "college_destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched.csv"),
    )

    # Voice grammar & handle_command support beacon/callouts toggles
    gram, _ = build_nav_command_grammar(str(PROJECT_ROOT / "college_destinations.json"))
    for cmd in ("beacon on", "beacon off", "callouts on", "callouts off"):
        assert cmd in gram

    assert nav.beacon_enabled is True and nav.callouts_enabled is True
    assert nav.handle_command("beacon off") == (True, ["Audio beacon off."])
    assert nav.beacon_enabled is False
    assert nav.handle_command("beacon on") == (True, ["Audio beacon on."])
    assert nav.beacon_enabled is True
    assert nav.handle_command("callouts off") == (True, ["Callouts off."])
    assert nav.callouts_enabled is False
    assert nav.handle_command("callouts on") == (True, ["Callouts on."])
    assert nav.callouts_enabled is True

    # Build straight synthetic walk past two places spaced 5 s apart, verifying 15 s rate limit & no repeat
    mg_lat, mg_lon = ro.main_gate
    nav.handle_command("take me to computer science building", loc=_make_fix(mg_lat, mg_lon, 0.0), now=0.0)
    assert nav.active
    nav.awaiting_start_orientation = False
    # Find two points well-separated (> 35 m apart) on the longest straight segment
    segs = nav.route_details["segments"]
    long_idx = max(range(len(segs)), key=lambda idx: segs[idx]["length_m"])
    c_start = segs[long_idx]["from_coords"]
    c_end = segs[long_idx]["to_coords"]
    seg_brg = bearing_deg(c_start[0], c_start[1], c_end[0], c_end[1])
    p_a_lat, p_a_lon = offset_lat_lon(
        c_start[0], c_start[1], north_m=10.0 * np.cos(np.radians(seg_brg)), east_m=10.0 * np.sin(np.radians(seg_brg))
    )
    p_b_lat, p_b_lon = offset_lat_lon(
        c_start[0], c_start[1], north_m=50.0 * np.cos(np.radians(seg_brg)), east_m=50.0 * np.sin(np.radians(seg_brg))
    )
    right_brg = (seg_brg + 90.0) % 360.0
    left_brg = (seg_brg - 90.0) % 360.0

    lm_a_lat, lm_a_lon = offset_lat_lon(
        p_a_lat, p_a_lon, north_m=10.0 * np.cos(np.radians(right_brg)), east_m=10.0 * np.sin(np.radians(right_brg))
    )
    lm_b_lat, lm_b_lon = offset_lat_lon(
        p_b_lat, p_b_lon, north_m=10.0 * np.cos(np.radians(left_brg)), east_m=10.0 * np.sin(np.radians(left_brg))
    )
    nav._callout_places = [
        {"spoken_name": "Birla Auditorium", "landmark_ref": "the Birla Auditorium", "lat": lm_a_lat, "lon": lm_a_lon},
        {"spoken_name": "Workshop", "landmark_ref": "the Workshop", "lat": lm_b_lat, "lon": lm_b_lon},
    ]
    nav.turn_events = []  # Clear turns so callout rate-limit is isolated clearly

    # Walk past Landmark A at t=10 -> callout fires
    nav.last_nav_speak_time = 0.0
    ev_a = nav.update(_make_fix(p_a_lat, p_a_lon, 10.0, bearing=seg_brg), now=10.0, heading=seg_brg)
    assert ev_a == [("callout", "Passing the Birla Auditorium on your right.", True)], ev_a

    # Walk past Landmark B only 5 s later (t=15 < 10+15) -> blocked by 15 s callout rate limit
    ev_b_early = nav.update(_make_fix(p_b_lat, p_b_lon, 15.0, bearing=seg_brg), now=15.0, heading=seg_brg)
    assert not any(et == "callout" for et, _, _ in ev_b_early), ev_b_early

    # Re-pass after 15 s cooldown (t=26) -> Landmark B now fires once (Landmark A is not repeated)
    ev_b_ok = nav.update(_make_fix(p_b_lat, p_b_lon, 26.0, bearing=seg_brg), now=26.0, heading=seg_brg)
    assert ev_b_ok == [("callout", "Passing the Workshop on your left.", True)], ev_b_ok

    # Never emit callout while inside an upcoming turn window
    nav._callout_places.append({
        "spoken_name": "Health Centre",
        "landmark_ref": "the Health Centre",
        "lat": p_a_lat,
        "lon": p_a_lon,
    })
    _xt_a, prog_a = nav.route_line_proj.project(p_a_lat, p_a_lon)
    nav.turn_events = [{
        "node_idx": 1,
        "dist_m": prog_a + 12.0,
        "entry_bearing": seg_brg,
        "target_bearing": (seg_brg + 90.0) % 360.0,
        "clock_hour": 3,
        "manoeuvre": "turn right",
        "onto_name": None,
        "landmark_ref": None,
        "action": "turn right",
        "action_cap": "Turn right",
        "warned_20": True,
        "warned_now": False,
    }]
    nav.next_turn_idx = 0
    ev_turn_win = nav.update(_make_fix(p_a_lat, p_a_lon, 45.0, bearing=seg_brg), now=45.0, heading=seg_brg)
    assert not any(et == "callout" for et, _, _ in ev_turn_win), ev_turn_win
    nav.stop()

    # Check Soundscape TTS fragment decomposition & vocabulary for both campuses
    decomp = assistant.decompose_tts_fragments("In 20 steps, turn right after the KC Library, 3 o'clock.")
    assert decomp == ["In 20 steps, turn right.", "after the KC Library.", "3 o'clock."]
    mutt_vocab = set(assistant.build_nav_vocabulary("destinations.json", "campus_graph.json"))
    col_vocab = set(assistant.build_nav_vocabulary("college_destinations.json", "college_graph.json"))
    assert "Audio beacon on." in mutt_vocab and "Callouts off." in col_vocab
    assert "Compass not available." in mutt_vocab and "Compass not available." in col_vocab
    assert f"Passing {format_landmark_ref('Birla Auditorium')} on your right." in col_vocab
    assert f"after {format_landmark_ref('KC Library')}." in col_vocab


def test_beacon_centered_and_compass_unavailable_when_no_reliable_heading():
    # 1. Provider with no IP Webcam/Termux sensors: even after a moving fix, dropping < 0.7 m/s must NOT keep stale GPS bearing
    hp = HeadingProvider(camera_url=None)
    moving = hp.get_heading(gps_fix={"speed": 1.2, "bearing": 135.0}, now_mono=100.0)
    assert moving["source"] == "gps" and moving["reliable"] is True
    assert abs(moving["heading"] - 135.0) < 1e-6

    stopped = hp.get_heading(gps_fix={"speed": 0.25, "bearing": 135.0}, now_mono=101.0)
    assert stopped["heading"] is None
    assert stopped["source"] == "none"
    assert stopped["reliable"] is False

    # 2. Sensor compass sample goes stale (> COMPASS_STALE_SEC) while stationary -> no stale panning
    hp._record_compass_sample(210.0, "ip_webcam", mag_norm=42.0, now_mono=200.0)
    live_sensor = hp.get_heading(gps_fix={"speed": 0.1, "bearing": 90.0}, now_mono=201.0)
    assert live_sensor["source"] == "ip_webcam" and live_sensor["reliable"] is True

    stale_sensor = hp.get_heading(gps_fix={"speed": 0.1, "bearing": 90.0}, now_mono=205.0)
    assert stale_sensor["heading"] is None
    assert stale_sensor["source"] == "none"
    assert stale_sensor["reliable"] is False

    # 3. "Compass not available." announced ONCE
    assert hp.consume_unavailable_hint(heading_info=stale_sensor) == "Compass not available."
    assert hp.consume_unavailable_hint(heading_info=stale_sensor) is None

    # 4. AudioBeacon plays centered ticks ONLY when no reliable heading (never pans using stale heading)
    beacon = AudioBeacon()
    beacon.update_state(
        active=True,
        enabled=True,
        user_heading=stale_sensor["heading"],
        heading_reliable=stale_sensor["reliable"],
        waypoint_bearing=90.0,  # would pan hard right if a stale/0 deg heading were guessed
        dist_to_turn_m=15.0,
        hazard_active=False,
        speaking=False,
    )
    tick1 = beacon.step(now_mono=10.0, play_audio=False)
    assert tick1 is not None
    assert tick1["region"] == "center"
    assert tick1["pan"] == 0.0
    assert tick1["left_gain"] == tick1["right_gain"]
    assert tick1["behind"] is False
    assert tick1["heading_reliable"] is False

    # Even if an accidental stale numeric user_heading is passed alongside heading_reliable=False, still centered
    beacon.update_state(
        active=True,
        enabled=True,
        user_heading=270.0,
        heading_reliable=False,
        waypoint_bearing=90.0,
        dist_to_turn_m=15.0,
        hazard_active=False,
        speaking=False,
    )
    tick2 = beacon.step(now_mono=12.0, play_audio=False)
    assert tick2 is not None
    assert tick2["region"] == "center"
    assert tick2["pan"] == 0.0
    assert tick2["left_gain"] == tick2["right_gain"]
    assert tick2["behind"] is False
    assert tick2["heading_reliable"] is False
