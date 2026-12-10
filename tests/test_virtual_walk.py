import os
from pathlib import Path
import sys
import tempfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
from gps_receiver import get_best_recent_location, start_gps_server
from route_optimizer import RouteOptimizer
from tools.simulate_walk import post_traccar_fix
from tools.virtual_walk import (
    MapRenderer,
    VirtualWalkRunner,
    VirtualWalkerState,
    advance_position,
    compute_nav_status,
    decode_key,
    resolve_start_position,
    rotate_heading,
)
from turn_by_turn_core import TurnByTurnNavigator, bearing_deg, haversine_m


def test_step_position_jitter_and_continuous_walk():
    lat0, lon0 = 13.3224522, 77.1466293

    # Single 0.75 m step East (90 deg) and North (0 deg)
    lat_e, lon_e = advance_position(lat0, lon0, 90.0, 0.75)
    assert abs(haversine_m(lat0, lon0, lat_e, lon_e) - 0.75) < 0.02
    assert abs(bearing_deg(lat0, lon0, lat_e, lon_e) - 90.0) < 1.0

    lat_n, lon_n = advance_position(lat0, lon0, 0.0, 0.75)
    assert abs(haversine_m(lat0, lon0, lat_n, lon_n) - 0.75) < 0.02
    assert abs(bearing_deg(lat0, lon0, lat_n, lon_n) - 0.0) < 1.0

    # Hold key continuous walk: 1.2 m/s * 2.5 s = 3.0 m while true position is NOT mutated by --noise-m
    st = VirtualWalkerState(lat0, lon0, heading_deg=180.0, heading_mode="keyboard", noise_m=5.0)
    st.step_continuous(2.5, now=10.0)
    assert abs(haversine_m(lat0, lon0, st.lat, st.lon) - 3.0) < 0.05
    true_lat, true_lon = st.lat, st.lon

    fix = st.build_post_fix(wall_time=1000.0, mono_time=10.2)
    assert (st.lat, st.lon) == (true_lat, true_lon)
    assert haversine_m(true_lat, true_lon, fix["lat"], fix["lon"]) <= 5.01
    assert fix["accuracy"] == 8.0 and fix["speed"] == 1.2

    # Key decoding check
    assert decode_key(ord("w")) == "up"
    assert decode_key(2490368) == "up"
    assert decode_key(2424832) == "left"
    assert decode_key(2555904) == "right"
    assert decode_key(ord("q")) == "quit"


def test_heading_keyboard_vs_phone_injection():
    assert rotate_heading(5.0, -15.0) == 350.0
    assert rotate_heading(350.0, 15.0) == 5.0

    kb = VirtualWalkerState(13.322, 77.146, heading_deg=0.0, heading_mode="keyboard")
    changed, hdg = kb.turn(15.0)
    assert changed and hdg == 15.0
    assert not kb.set_phone_heading(210.0, source="ipwebcam_rotvec")
    assert kb.heading_deg == 15.0

    class FakePhoneCompass:
        def __init__(self, angle):
            self.angle = angle
            self.hint = None

        def get_heading(self, gps_fix=None):
            return {"heading": self.angle, "source": "ipwebcam_rotvec", "unstable": False}

        def consume_unstable_hint(self):
            h = self.hint
            self.hint = None
            return h

    phone_state = VirtualWalkerState(13.322, 77.146, heading_deg=0.0, heading_mode="phone")
    # Keyboard turn keys are ignored in phone heading mode
    changed_p, hdg_p = phone_state.turn(15.0)
    assert not changed_p and hdg_p == 0.0

    fake_hp = FakePhoneCompass(242.5)
    runner = VirtualWalkRunner(
        route_optimizer=None,
        navigator=None,
        walker_state=phone_state,
        heading_provider=fake_hp,
        gps_post_fn=lambda *a: {"status": "success"},
        get_location_fn=lambda _acc: None,
        speak_fn=lambda _m: None,
        beep_fn=lambda: None,
    )
    runner.sync_phone_heading()
    assert phone_state.heading_deg == 242.5
    assert "ipwebcam_rotvec" in phone_state.heading_source_label


def test_virtual_walk_runner_end_to_end_gps_and_map_render():
    tmp_dir = tempfile.mkdtemp(prefix="vw_smoke_")
    gps_file = os.path.join(tmp_dir, "latest_gps.json")
    log_file = os.path.join(tmp_dir, "nav_log.csv")
    unmatched_file = os.path.join(tmp_dir, "unmatched.csv")

    srv = start_gps_server(port=0, filename=gps_file, print_urls=False)
    port = srv.server_address[1]
    try:
        ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
        nav = TurnByTurnNavigator(
            ro,
            destinations_path=str(PROJECT_ROOT / "destinations.json"),
            log_path=log_file,
            unmatched_log_path=unmatched_file,
        )
        lat0, lon0, lbl = resolve_start_position(
            "Main Gate",
            route_optimizer=ro,
            destinations_path=str(PROJECT_ROOT / "destinations.json"),
            campus_graph_path=str(PROJECT_ROOT / "campus_graph.json"),
        )
        assert lbl == "Main Gate"

        details = ro.calculate_route_details(lat0, lon0, "CITY CENTRAL LIBRARY", spoken_name="City Central Library")
        seg0_brg = details["segments"][0]["entry_bearing"]
        opp_hdg = (seg0_brg + 180.0) % 360.0

        state = VirtualWalkerState(lat0, lon0, heading_deg=opp_hdg, heading_mode="keyboard")
        spoken = []
        beeps = []
        runner = VirtualWalkRunner(
            route_optimizer=ro,
            navigator=nav,
            walker_state=state,
            gps_post_url=f"http://127.0.0.1:{port}/",
            gps_filename=gps_file,
            nav_only=True,
            gps_post_fn=post_traccar_fix,
            get_location_fn=lambda max_acc: get_best_recent_location(filename=gps_file, max_accuracy_m=max_acc),
            speak_fn=spoken.append,
            beep_fn=lambda: beeps.append(1),
        )

        # POST initial fix through real HTTP gps_receiver
        assert runner.post_current_fix(force=True, now=1.0)
        runner.handle_command_item("take me to library", from_voice=False, now=1.5)
        assert nav.active
        assert any("Starting." in s for s in spoken)
        assert any(s == "Turn around." for s in spoken)

        # Rotate via keyboard to align with first street -> align beep + Walk straight
        state.heading_deg = seg0_brg
        runner.step_navigation(now=2.0)
        assert len(beeps) >= 1
        assert any(s.startswith("Walk straight,") for s in spoken)

        # Step forward & check live status metrics and map rendering
        state.step_once(now=2.5)
        assert runner.post_current_fix(force=True, now=2.6)
        status = compute_nav_status(nav, state)
        assert status["active"] is True
        assert status["segment_bearing_deg"] is not None
        assert status["clock_dir"] == 12

        renderer = MapRenderer(
            campus_graph_path=str(PROJECT_ROOT / "campus_graph.json"),
            destinations_path=str(PROJECT_ROOT / "destinations.json"),
            route_optimizer=ro,
        )
        img = renderer.render(state, nav, status, gps_ok=True, voice_status="Ready")
        assert isinstance(img, np.ndarray) and img.shape == (renderer.height, renderer.width, 3) and img.dtype == np.uint8

        runner.handle_command_item("where am i", from_voice=False, now=3.0)
        assert any("from you." in s and "o'clock" in s for s in spoken), spoken
        runner.handle_command_item("how far", from_voice=False, now=3.2)
        assert any("City Central Library is at" in s and "o'clock" in s for s in spoken), spoken
        runner.handle_command_item("stop navigation", from_voice=False, now=3.5)
        assert not nav.active and spoken[-1] == "Navigation stopped."
    finally:
        srv.shutdown()
        for p in (gps_file, log_file, unmatched_file):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass


def test_assistant_no_camera_flag():
    assert assistant.parse_args([]).no_camera is False
    assert assistant.parse_args(["--no-camera"]).no_camera is True
