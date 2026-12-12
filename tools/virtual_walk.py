"""
Interactive desk virtual-walk tester for Jarvis campus turn-by-turn navigation.

Drives the real navigation pipeline from the desk with no camera / YOLO / depth:
  - Real GPS path: POSTs nested Traccar JSON fixes (8 m accuracy, current UTC timestamp)
    to gps_receiver.py -> latest_gps.json -> get_best_recent_location().
  - Real command & routing path: assistant.route_user_command -> TurnByTurnNavigator -> nav_log.csv.
  - Real TTS audio path: assistant.tts_loop + tts_cache MP3 playback + alignment beeps through
    the laptop speakers/earphones, plus optional live wake-word voice input AND typed commands.
  - Controls: Up / W to step 0.75 m (hold to walk at 1.2 m/s), Left / Right (or A / D) to turn 15 deg
    in --heading keyboard mode, or use --heading phone to read the real IP Webcam /sensors.json compass.
"""

import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import random
import re
import sys
import tempfile
import threading
import time

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

import assistant
from audio_beacon import AudioBeacon
from compass_heading import HeadingProvider, sensors_url_from_camera_url
from config_manager import (
    get_campus_files,
    get_nav_only,
    get_nav_tuning,
    get_picovoice_key,
    get_porcupine_sensitivity,
    get_step_length,
    get_vad_min_rms,
    get_vosk_debounce_s,
    get_vosk_grammar,
    get_vosk_model_dir,
    get_wake_engine,
    get_wake_fallback_enabled,
    get_wake_keyword,
    get_wake_model_path,
    get_wake_phrase,
    get_wake_threshold,
    get_whisper_chunk_s,
    load_config,
)
from gps_receiver import (
    GPS_FILENAME,
    ensure_gps_receiver,
    get_best_recent_location,
    sanitize_gps_file,
)
from hazard_database import HazardDatabase
from route_optimizer import RouteOptimizer
try:
    from tools.adb_gps_bridge import resolve_adb_path
except ImportError:
    resolve_adb_path = None

def _find_adb_path():
    if resolve_adb_path is not None:
        try:
            return resolve_adb_path()
        except FileNotFoundError:
            pass
    return "adb"
from tools.simulate_walk import offset_lat_lon, post_traccar_fix
from turn_by_turn_core import (
    DEFAULT_STEP_LENGTH_M,
    TurnByTurnNavigator,
    bearing_deg,
    bearing_to_clock,
    haversine_m,
    load_destinations,
    match_destination,
    meters_per_deg,
)
from voice_engine import (
    VoiceEngine,
    build_nav_command_grammar,
    play_listening_beep,
)


WINDOW_TITLE = "Jarvis Virtual Walk Map"
KEY_TURN_STEP_DEG = 15.0
DEFAULT_WALK_SPEED_MPS = 1.2
DEFAULT_FIX_ACCURACY_M = 8.0
GPS_HEARTBEAT_SEC = 1.0
HOLD_WALK_DELAY_SEC = 0.22

# Cross-platform OpenCV waitKeyEx codes for Arrow keys
_UP_KEYCODES = {2490368, 0x260000, 65362, 63232, ord("w"), ord("W")}
_LEFT_KEYCODES = {2424832, 0x250000, 65361, 63234, ord("a"), ord("A")}
_RIGHT_KEYCODES = {2555904, 0x270000, 65363, 63235, ord("d"), ord("D")}
_QUIT_KEYCODES = {27, ord("q"), ord("Q")}


def advance_position(lat, lon, heading_deg, distance_m):
    """Move WGS84 (lat, lon) by distance_m meters in compass direction heading_deg [0, 360)."""
    dist = float(distance_m)
    if dist == 0.0:
        return float(lat), float(lon)
    rad = math.radians(float(heading_deg))
    north_m = dist * math.cos(rad)
    east_m = dist * math.sin(rad)
    m_lat, m_lon = meters_per_deg(float(lat))
    new_lat = float(lat) + (north_m / m_lat)
    new_lon = float(lon) + (east_m / m_lon)
    return new_lat, new_lon


def apply_gps_jitter(lat, lon, noise_m, rng=None):
    """Apply random radial GPS jitter within noise_m meters without mutating true coordinates."""
    n_m = float(noise_m or 0.0)
    if n_m <= 0.0:
        return float(lat), float(lon)
    r_gen = rng if rng is not None else random
    ang = r_gen.uniform(0.0, 2.0 * math.pi)
    rad = r_gen.uniform(0.0, n_m)
    return offset_lat_lon(lat, lon, north_m=rad * math.cos(ang), east_m=rad * math.sin(ang))


def rotate_heading(heading_deg, delta_deg):
    """Rotate compass heading [0, 360) by signed delta_deg."""
    return (float(heading_deg) + float(delta_deg)) % 360.0


def decode_key(raw_key):
    """Decode cv2.waitKeyEx value into 'up', 'left', 'right', 'quit', or None."""
    if raw_key is None or raw_key < 0:
        return None
    if raw_key in _UP_KEYCODES:
        return "up"
    if raw_key in _LEFT_KEYCODES:
        return "left"
    if raw_key in _RIGHT_KEYCODES:
        return "right"
    if raw_key in _QUIT_KEYCODES:
        return "quit"
    low_byte = raw_key & 0xFF
    if low_byte in (27, ord("q"), ord("Q")):
        return "quit"
    if low_byte in (ord("w"), ord("W")):
        return "up"
    if low_byte in (ord("a"), ord("A")):
        return "left"
    if low_byte in (ord("d"), ord("D")):
        return "right"
    return None


def resolve_start_position(
    start_arg,
    route_optimizer=None,
    destinations_path="destinations.json",
    campus_graph_path="campus_graph.json",
):
    """
    Resolve --start ('Main Gate', any destination name/alias, or 'lat,lon') into (lat, lon, label).
    """
    raw = str(start_arg or "Main Gate").strip()
    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        return float(parts[0]), float(parts[1]), f"{float(parts[0]):.5f},{float(parts[1]):.5f}"

    dests = load_destinations(destinations_path, route_optimizer=route_optimizer)
    status, match = match_destination(raw, dests, threshold=65.0)
    if status == "match" and match is not None and match.get("lat") is not None:
        return float(match["lat"]), float(match["lon"]), match["spoken_name"]
    if status == "ambiguous" and isinstance(match, tuple) and match[0].get("lat") is not None:
        return float(match[0]["lat"]), float(match[0]["lon"]), match[0]["spoken_name"]

    if route_optimizer is not None and getattr(route_optimizer, "main_gate", None) is not None:
        if raw.lower() in ("main gate", "gate", ""):
            lat, lon = route_optimizer.main_gate
            return float(lat), float(lon), "Main Gate"

    if os.path.exists(campus_graph_path):
        with open(campus_graph_path, "r", encoding="utf-8") as f:
            cg = json.load(f)
        mg = cg.get("main_gate")
        if mg and raw.lower() in ("main gate", "gate", ""):
            return float(mg["lat"]), float(mg["lon"]), "Main Gate"

    raise ValueError(f"Could not resolve start location '{start_arg}'. Use 'Main Gate', a destination name, or 'lat,lon'.")


def _is_window_focused(window_title):
    """Best-effort check on Windows so global key polling only acts when our map window has focus."""
    if not sys.platform.startswith("win"):
        return False
    try:
        import ctypes

        user32 = ctypes.windll.user32
        fg = user32.GetForegroundWindow()
        hwnd = user32.FindWindowW(None, str(window_title))
        return bool(fg and hwnd and fg == hwnd)
    except Exception:
        return False


def _poll_windows_hold_keys(window_title):
    """Return set of currently held movement/turn actions ('up', 'left', 'right') when focused."""
    if not _is_window_focused(window_title):
        return set()
    try:
        import ctypes

        user32 = ctypes.windll.user32
        held = set()
        if (user32.GetAsyncKeyState(0x26) & 0x8000) or (user32.GetAsyncKeyState(0x57) & 0x8000):
            held.add("up")
        if (user32.GetAsyncKeyState(0x25) & 0x8000) or (user32.GetAsyncKeyState(0x41) & 0x8000):
            held.add("left")
        if (user32.GetAsyncKeyState(0x27) & 0x8000) or (user32.GetAsyncKeyState(0x44) & 0x8000):
            held.add("right")
        return held
    except Exception:
        return set()


class VirtualWalkerState:
    """Pure state container for virtual position, heading, jittered fixes, and spoken cue history."""

    def __init__(
        self,
        lat,
        lon,
        heading_deg=90.0,
        heading_mode="keyboard",
        step_length=DEFAULT_STEP_LENGTH_M,
        walk_speed_mps=DEFAULT_WALK_SPEED_MPS,
        noise_m=0.0,
        accuracy_m=DEFAULT_FIX_ACCURACY_M,
        seed=42,
    ):
        self.lat = float(lat)
        self.lon = float(lon)
        self.heading_deg = float(heading_deg) % 360.0
        self.heading_mode = str(heading_mode or "keyboard").lower()
        self.step_length = float(step_length)
        self.walk_speed_mps = float(walk_speed_mps)
        self.noise_m = float(noise_m or 0.0)
        self.accuracy_m = float(accuracy_m)
        self.rng = random.Random(seed)

        self.heading_source_label = "keyboard" if self.heading_mode == "keyboard" else "phone: connecting..."
        self.heading_reliable = self.heading_mode == "keyboard"
        self.compass_unstable = False
        self.last_fix_lat = float(lat)
        self.last_fix_lon = float(lon)
        self.last_move_time = -999.0
        self.last_post_time = -999.0
        self._last_fix_epoch = 0.0
        self.last_spoken_cue = "Ready. Type a command or say Jarvis."
        self.trail = deque(maxlen=250)
        self.trail.append((self.lat, self.lon))
        self.steps_taken = 0

    def step_once(self, now=None):
        """Advance one discrete step (0.75 m) along current heading."""
        now_ts = time.monotonic() if now is None else float(now)
        self.lat, self.lon = advance_position(self.lat, self.lon, self.heading_deg, self.step_length)
        self.last_move_time = now_ts
        self.steps_taken += 1
        self.trail.append((self.lat, self.lon))
        return self.lat, self.lon

    def step_continuous(self, dt_sec, now=None):
        """Advance smoothly at walk_speed_mps (1.2 m/s) while walk key is held."""
        dt = max(0.0, float(dt_sec))
        if dt <= 0.0:
            return self.lat, self.lon
        now_ts = time.monotonic() if now is None else float(now)
        self.lat, self.lon = advance_position(
            self.lat,
            self.lon,
            self.heading_deg,
            self.walk_speed_mps * dt,
        )
        self.last_move_time = now_ts
        if not self.trail or haversine_m(self.trail[-1][0], self.trail[-1][1], self.lat, self.lon) >= 0.4:
            self.trail.append((self.lat, self.lon))
        return self.lat, self.lon

    def turn(self, delta_deg):
        """Rotate heading by delta_deg when in keyboard mode; ignored in phone mode."""
        if self.heading_mode != "keyboard":
            return False, self.heading_deg
        self.heading_deg = rotate_heading(self.heading_deg, delta_deg)
        return True, self.heading_deg

    def set_phone_heading(self, heading_deg, source=None, unstable=False, reliable=None):
        """Inject live phone compass heading when --heading phone is active."""
        self.compass_unstable = bool(unstable)
        if source:
            self.heading_source_label = f"phone: {source}"
        if self.heading_mode == "phone":
            is_rel = (heading_deg is not None) if reliable is None else (bool(reliable) and heading_deg is not None)
            self.heading_reliable = bool(is_rel)
            if is_rel and heading_deg is not None:
                self.heading_deg = float(heading_deg) % 360.0
                return True
        return False

    def build_post_fix(self, wall_time=None, mono_time=None):
        """
        Build one Traccar-ready fix dict around true (lat, lon) with optional --noise-m jitter
        and strictly increasing UTC ISO timestamp.
        """
        now_w = time.time() if wall_time is None else float(wall_time)
        now_m = time.monotonic() if mono_time is None else float(mono_time)
        if now_w <= self._last_fix_epoch:
            now_w = self._last_fix_epoch + 0.002
        self._last_fix_epoch = now_w

        rep_lat, rep_lon = apply_gps_jitter(self.lat, self.lon, self.noise_m, rng=self.rng)
        self.last_fix_lat = rep_lat
        self.last_fix_lon = rep_lon
        is_moving = (now_m - self.last_move_time) <= 1.2
        spd = self.walk_speed_mps if is_moving else 0.0
        ts_iso = datetime.fromtimestamp(now_w, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        return {
            "lat": rep_lat,
            "lon": rep_lon,
            "accuracy": self.accuracy_m,
            "speed": spd,
            "bearing": self.heading_deg,
            "timestamp_iso": ts_iso,
        }


def compute_nav_status(navigator, walker_state):
    """
    Compute live on-screen status fields:
      - distance to next turn (or destination if on final stretch)
      - active segment bearing vs user heading
      - current relative clock direction (1..12 o'clock)
    """
    heading = float(walker_state.heading_deg) % 360.0
    if not navigator or not navigator.active or not navigator.route_details:
        return {
            "active": False,
            "dest_name": None,
            "next_turn_dist_m": None,
            "next_turn_steps": None,
            "next_turn_action": "",
            "remaining_total_m": None,
            "segment_bearing_deg": None,
            "heading_deg": heading,
            "clock_dir": None,
            "turn_clock_dir": None,
        }

    lat, lon = walker_state.lat, walker_state.lon
    proj = getattr(navigator, "route_line_proj", None)
    if proj is not None:
        _xt, progress_m = proj.project(lat, lon)
    else:
        progress_m = 0.0

    rem_road_m = max(0.0, float(navigator.total_road_m) - progress_m)
    rem_total_m = rem_road_m + float(navigator.route_details.get("last_leg_m", 0.0))

    seg_brg = navigator._segment_bearing_at(progress_m)
    if seg_brg is None:
        target_lat = navigator.route_details.get("target_lat")
        target_lon = navigator.route_details.get("target_lon")
        if target_lat is not None and target_lon is not None:
            seg_brg = bearing_deg(lat, lon, float(target_lat), float(target_lon))

    clock_dir = bearing_to_clock(heading, seg_brg) if seg_brg is not None else None

    next_ev = None
    if navigator.next_turn_idx < len(navigator.turn_events):
        next_ev = navigator.turn_events[navigator.next_turn_idx]

    if next_ev is not None:
        next_turn_dist_m = max(0.0, float(next_ev["dist_m"]) - progress_m)
        next_turn_steps = max(0, int(round(next_turn_dist_m / float(navigator.step_length or DEFAULT_STEP_LENGTH_M))))
        next_turn_action = next_ev.get("action_cap") or next_ev.get("action") or "Turn"
        turn_clock_dir = bearing_to_clock(heading, float(next_ev["target_bearing"]))
    else:
        next_turn_dist_m = rem_total_m
        next_turn_steps = max(0, int(round(next_turn_dist_m / float(navigator.step_length or DEFAULT_STEP_LENGTH_M))))
        next_turn_action = "Arrive"
        turn_clock_dir = clock_dir

    return {
        "active": True,
        "dest_name": (navigator.current_dest or {}).get("spoken_name"),
        "next_turn_dist_m": next_turn_dist_m,
        "next_turn_steps": next_turn_steps,
        "next_turn_action": next_turn_action,
        "remaining_total_m": rem_total_m,
        "segment_bearing_deg": float(seg_brg) % 360.0 if seg_brg is not None else None,
        "heading_deg": heading,
        "clock_dir": clock_dir,
        "turn_clock_dir": turn_clock_dir,
    }


def _short_label(name):
    abbr = {
        "City Central Library": "Library",
        "Shivakumar Swamiji Gadduge": "Swamiji Gadduge",
        "Shri Atavi Shivayogi Gadduge": "Atavi Gadduge",
        "Samudaya Bhavana": "Samudaya",
        "Kalyana Mantapa": "Kalyana Mantapa",
        "Exhibition Center": "Exhibition",
    }
    return abbr.get(name, name)


class MapRenderer:
    """OpenCV 2D campus map renderer showing paths, route, walker dot+arrow, cue text, and status HUD."""

    def __init__(
        self,
        campus_graph_path="campus_graph.json",
        destinations_path="destinations.json",
        route_optimizer=None,
        width=980,
        height=760,
        hud_height=125,
    ):
        self.width = int(width)
        self.height = int(height)
        self.hud_height = int(hud_height)
        self.map_height = self.height - self.hud_height

        self.boundary_pts = []
        self.edges_geom = []
        if os.path.exists(campus_graph_path):
            with open(campus_graph_path, "r", encoding="utf-8") as f:
                cg = json.load(f)
            self.boundary_pts = [tuple(pt) for pt in cg.get("boundary_polygon", [])]
            for edge in cg.get("edges", []):
                geom = edge.get("geometry")
                if geom and len(geom) >= 2:
                    self.edges_geom.append([tuple(pt) for pt in geom])

        self.destinations = load_destinations(destinations_path, route_optimizer=route_optimizer)
        all_pts = list(self.boundary_pts)
        for g in self.edges_geom:
            all_pts.extend(g)
        for d in self.destinations:
            if d.get("lat") is not None and d.get("lon") is not None:
                all_pts.append((float(d["lat"]), float(d["lon"])))

        if not all_pts:
            all_pts = [(13.318, 77.145), (13.324, 77.152)]

        lats = [p[0] for p in all_pts]
        lons = [p[1] for p in all_pts]
        min_lat, max_lat = min(lats), max(lats)
        min_lon, max_lon = min(lons), max(lons)
        pad_lat = max(0.0004, (max_lat - min_lat) * 0.07)
        pad_lon = max(0.0004, (max_lon - min_lon) * 0.07)
        self.min_lat = min_lat - pad_lat
        self.max_lat = max_lat + pad_lat
        self.min_lon = min_lon - pad_lon
        self.max_lon = max_lon + pad_lon

        ref_lat = 0.5 * (self.min_lat + self.max_lat)
        m_lat, m_lon = meters_per_deg(ref_lat)
        span_m_y = max(1.0, (self.max_lat - self.min_lat) * m_lat)
        span_m_x = max(1.0, (self.max_lon - self.min_lon) * m_lon)
        usable_w = max(100.0, self.width - 40.0)
        usable_h = max(100.0, self.map_height - 40.0)
        self.px_per_m = min(usable_w / span_m_x, usable_h / span_m_y)
        self.m_lat = m_lat
        self.m_lon = m_lon
        self.x_offset = (self.width - span_m_x * self.px_per_m) * 0.5
        self.y_offset = (self.map_height - span_m_y * self.px_per_m) * 0.5

    def latlon_to_xy(self, lat, lon):
        x = self.x_offset + ((float(lon) - self.min_lon) * self.m_lon * self.px_per_m)
        y = self.y_offset + ((self.max_lat - float(lat)) * self.m_lat * self.px_per_m)
        return int(round(x)), int(round(y))

    def render(self, walker_state, navigator, status_info, gps_ok=True, voice_status="Ready"):
        canvas = np.full((self.height, self.width, 3), (26, 29, 36), dtype=np.uint8)

        # Campus boundary polygon
        if len(self.boundary_pts) >= 3:
            b_arr = np.array([self.latlon_to_xy(p[0], p[1]) for p in self.boundary_pts], dtype=np.int32)
            cv2.polylines(canvas, [b_arr], isClosed=True, color=(55, 65, 82), thickness=2, lineType=cv2.LINE_AA)

        # Campus walk paths
        for geom in self.edges_geom:
            e_arr = np.array([self.latlon_to_xy(p[0], p[1]) for p in geom], dtype=np.int32)
            cv2.polylines(canvas, [e_arr], isClosed=False, color=(95, 105, 120), thickness=2, lineType=cv2.LINE_AA)

        # Campus destinations
        active_dest_name = status_info.get("dest_name")
        for d in self.destinations:
            if d.get("lat") is None or d.get("lon") is None:
                continue
            dx, dy = self.latlon_to_xy(d["lat"], d["lon"])
            is_selected = active_dest_name and d["spoken_name"] == active_dest_name
            is_water = bool(d.get("is_water"))
            color = (0, 220, 255) if is_selected else ((230, 175, 50) if is_water else (160, 185, 210))
            radius = 7 if is_selected else 4
            cv2.circle(canvas, (dx, dy), radius, color, -1, lineType=cv2.LINE_AA)
            label = _short_label(d["spoken_name"])
            cv2.putText(
                canvas,
                label,
                (dx + 7, dy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38 if not is_selected else 0.46,
                color,
                1 if not is_selected else 2,
                cv2.LINE_AA,
            )

        # Planned route polyline & target marker
        if navigator and navigator.active and navigator.route_details:
            poly = navigator.route_details.get("polyline_coords") or []
            if len(poly) >= 2:
                r_arr = np.array([self.latlon_to_xy(p[0], p[1]) for p in poly], dtype=np.int32)
                cv2.polylines(canvas, [r_arr], isClosed=False, color=(80, 235, 120), thickness=4, lineType=cv2.LINE_AA)
            for ev in navigator.turn_events:
                dist_ev = float(ev.get("dist_m", 0.0))
                if navigator.route_line_proj and len(navigator.route_line_proj.coords) >= 2:
                    # Locate turn node from polyline segments using segment node_idx
                    segs = navigator.route_details.get("segments") or []
                    n_idx = int(ev.get("node_idx", 0))
                    if 0 <= n_idx < len(segs):
                        t_lat, t_lon = segs[n_idx]["from_coords"]
                        tx, ty = self.latlon_to_xy(t_lat, t_lon)
                        cv2.circle(canvas, (tx, ty), 5, (0, 235, 255), -1, lineType=cv2.LINE_AA)
            tgt_lat = navigator.route_details.get("target_lat")
            tgt_lon = navigator.route_details.get("target_lon")
            if tgt_lat is not None and tgt_lon is not None:
                gx, gy = self.latlon_to_xy(tgt_lat, tgt_lon)
                cv2.circle(canvas, (gx, gy), 10, (0, 220, 255), 2, lineType=cv2.LINE_AA)

        # Walked breadcrumb trail
        if len(walker_state.trail) >= 2:
            t_arr = np.array([self.latlon_to_xy(p[0], p[1]) for p in walker_state.trail], dtype=np.int32)
            cv2.polylines(canvas, [t_arr], isClosed=False, color=(255, 160, 60), thickness=2, lineType=cv2.LINE_AA)

        # Noisy GPS fix dot if jitter is enabled
        if walker_state.noise_m > 0.0:
            fx, fy = self.latlon_to_xy(walker_state.last_fix_lat, walker_state.last_fix_lon)
            cv2.circle(canvas, (fx, fy), 4, (70, 140, 255), -1, lineType=cv2.LINE_AA)

        # True walker position dot + compass heading arrow
        wx, wy = self.latlon_to_xy(walker_state.lat, walker_state.lon)
        rad = math.radians(walker_state.heading_deg)
        arrow_len = 26.0
        ax = int(round(wx + arrow_len * math.sin(rad)))
        ay = int(round(wy - arrow_len * math.cos(rad)))
        cv2.circle(canvas, (wx, wy), 8, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (wx, wy), 8, (40, 200, 255), 2, lineType=cv2.LINE_AA)
        cv2.arrowedLine(canvas, (wx, wy), (ax, ay), (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.35)

        # Top mini help bar
        mode_tag = f"Heading: {walker_state.heading_source_label}"
        controls_hint = "Up/W: Step 0.75m (hold 1.2m/s) | Left/Right: Turn 15 deg | Q: Quit | Terminal: type commands"
        if walker_state.heading_mode == "phone":
            controls_hint = "Up/W: Step 0.75m (hold 1.2m/s) | Rotate chair/phone for heading | Q: Quit"
        cv2.rectangle(canvas, (0, 0), (self.width, 28), (18, 20, 25), -1)
        cv2.putText(canvas, f"{controls_hint}   [{mode_tag}]", (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (185, 205, 225), 1, cv2.LINE_AA)

        # Bottom HUD panel: status line + last spoken cue
        hud_y = self.map_height
        cv2.rectangle(canvas, (0, hud_y), (self.width, self.height), (16, 18, 22), -1)
        cv2.line(canvas, (0, hud_y), (self.width, hud_y), (70, 82, 100), 1)

        if status_info.get("active"):
            nt_m = status_info.get("next_turn_dist_m")
            nt_st = status_info.get("next_turn_steps")
            nt_act = status_info.get("next_turn_action", "")
            seg_b = status_info.get("segment_bearing_deg")
            hdg = status_info.get("heading_deg")
            clk = status_info.get("clock_dir")
            tclk = status_info.get("turn_clock_dir")
            seg_str = f"{seg_b:.0f} deg" if seg_b is not None else "--"
            clk_str = f"{clk} o'clock" if clk is not None else "--"
            turn_clk_str = f" | Turn @ {tclk} o'clock" if tclk is not None else ""
            status_line = (
                f"Dest: {status_info.get('dest_name')} | "
                f"Next turn: {nt_m:.1f}m ({nt_st} st, {nt_act}) | "
                f"Seg: {seg_str} vs Hdg: {hdg:.0f} deg | "
                f"Clock: {clk_str}{turn_clk_str}"
            )
            status_col = (120, 255, 160)
        else:
            status_line = (
                f"Idle | Pos: {walker_state.lat:.6f}, {walker_state.lon:.6f} | "
                f"Heading: {walker_state.heading_deg:.0f} deg ({walker_state.heading_mode}) | "
                f"Noise: {walker_state.noise_m:.1f}m | GPS: {'OK' if gps_ok else 'WAIT'} | Mic: {voice_status}"
            )
            status_col = (195, 210, 230)

        cv2.putText(canvas, status_line[:118], (12, hud_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_col, 1, cv2.LINE_AA)
        cue_text = walker_state.last_spoken_cue or "(none)"
        cv2.putText(canvas, f"Last cue: {cue_text[:102]}", (12, hud_y + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 230, 140), 1, cv2.LINE_AA)
        if walker_state.compass_unstable:
            cv2.putText(canvas, "Compass unstable - calibrate phone compass (figure-8)", (12, hud_y + 96), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 160, 255), 1, cv2.LINE_AA)
        else:
            cv2.putText(
                canvas,
                "Typed cmds: take me to <place> | where am i | how far | yes | no | stop navigation | list places | quit",
                (12, hud_y + 96),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (140, 155, 175),
                1,
                cv2.LINE_AA,
            )
        return canvas


class VirtualWalkRunner:
    """Orchestrates GPS fix POSTs, navigation updates, typed/voice command routing, and audio cues."""

    def __init__(
        self,
        route_optimizer,
        navigator,
        walker_state,
        gps_post_url="http://127.0.0.1:8081/",
        gps_filename=GPS_FILENAME,
        nav_only=True,
        heading_provider=None,
        voice_engine=None,
        gps_post_fn=None,
        get_location_fn=None,
        speak_fn=None,
        beep_fn=None,
        now_fn=None,
        audio_beacon=None,
    ):
        self.ro = route_optimizer
        self.nav = navigator
        self.state = walker_state
        self.gps_post_url = gps_post_url
        self.gps_filename = gps_filename
        self.nav_only = bool(nav_only)
        self.heading_provider = heading_provider
        self.voice_engine = voice_engine
        self.gps_post_fn = gps_post_fn or post_traccar_fix
        self.get_location_fn = get_location_fn or (
            lambda max_acc: get_best_recent_location(filename=self.gps_filename, max_accuracy_m=max_acc)
        )
        self.speak_fn = speak_fn or (lambda msg: assistant.speak(msg, allow_network=False, priority=assistant.PRIORITY_NAV))
        self.beep_fn = beep_fn or (lambda: play_listening_beep(assistant.TTS_CACHE_DIR))
        self.now_fn = now_fn or time.monotonic
        self.audio_beacon = audio_beacon

        self.calibration_start_fix = None
        self.last_waiting_gps_warning = 0.0
        self.spoken_history = []
        self.beep_count = 0

    def _emit_speech(self, msg):
        text = " ".join(str(msg or "").strip().split())
        if not text:
            return
        self.state.last_spoken_cue = text
        self.spoken_history.append(text)
        self.speak_fn(text)

    def _emit_beep(self):
        self.beep_count += 1
        self.beep_fn()

    def post_current_fix(self, force=False, now=None):
        """POST walker position as a fresh Traccar fix; rate-limited to 1 Hz unless force=True."""
        now_m = self.now_fn() if now is None else float(now)
        if not force and (now_m - self.state.last_post_time) < GPS_HEARTBEAT_SEC:
            return False
        fix_data = self.state.build_post_fix(mono_time=now_m)
        try:
            res = self.gps_post_fn(
                self.gps_post_url,
                fix_data["lat"],
                fix_data["lon"],
                fix_data["accuracy"],
                fix_data["speed"],
                fix_data["bearing"],
                fix_data["timestamp_iso"],
            )
        except Exception as exc:
            print(f"[VirtualWalk GPS] POST error: {exc}")
            return False

        if isinstance(res, dict):
            status_val = str(res.get("status") or "").lower()
            ok = status_val in ("success", "ignored", "ok")
        elif isinstance(res, tuple):
            ok = bool(res[0])
        else:
            ok = bool(res)

        if ok:
            self.state.last_post_time = now_m
        else:
            print(f"[VirtualWalk GPS] POST failed: {res}")
        return ok

    def sync_phone_heading(self):
        """Poll HeadingProvider in --heading phone mode."""
        if self.state.heading_mode != "phone" or self.heading_provider is None:
            return None
        info = self.heading_provider.get_heading(gps_fix=None)
        unstable_hint = self.heading_provider.consume_unstable_hint()
        rel = bool(info.get("reliable", info.get("heading") is not None))
        self.state.set_phone_heading(
            info.get("heading"),
            source=info.get("source"),
            unstable=bool(info.get("unstable")),
            reliable=rel,
        )
        if unstable_hint:
            self._emit_speech(unstable_hint)
        if self.nav is not None and getattr(self.nav, "active", False):
            consume_unavail = getattr(self.heading_provider, "consume_unavailable_hint", None)
            if callable(consume_unavail):
                unavail_hint = consume_unavail(heading_info=info)
                if unavail_hint:
                    self._emit_speech(unavail_hint)
        return info.get("heading")

    def handle_command_item(self, raw_payload, from_voice=False, now=None):
        """Route one typed or voice command through real assistant.route_user_command."""
        if isinstance(raw_payload, dict):
            question = str(raw_payload.get("text") or "").strip()
            voice_conf = raw_payload.get("confidence")
        else:
            question = str(raw_payload or "").strip()
            voice_conf = None
        if not question:
            return

        self.sync_phone_heading()
        cur_loc = self.get_location_fn(self.ro.start_max_accuracy_m)
        try:
            if self.voice_engine is not None:
                self.voice_engine.set_confirmation_active(False)
            route_target, route_payload = assistant.route_user_command(
                question,
                self.nav,
                loc=cur_loc,
                calibration_active=(self.calibration_start_fix is not None),
                nav_only=self.nav_only,
                voice_confidence=voice_conf,
                heading=self.state.heading_deg,
            )
            if route_target == "nav":
                for nav_msg in route_payload:
                    self._emit_speech(nav_msg)
            elif route_target == "gemini":
                msg = "Virtual walk only tests navigation commands. Try take me to library."
                self._emit_speech(msg)
        finally:
            if self.voice_engine is not None:
                pending_conf = getattr(self.nav, "pending_confirmation", None) is not None
                self.voice_engine.set_confirmation_active(pending_conf)
                if from_voice and pending_conf:
                    self.voice_engine.open_confirmation_window()

    def step_navigation(self, now=None):
        """Poll latest_gps.json via get_best_recent_location() and update TurnByTurnNavigator."""
        now_m = self.now_fn() if now is None else float(now)
        self.sync_phone_heading()
        if not (self.nav.active or getattr(self.nav, "pending_route", None) is not None):
            return []
        if assistant.is_voice_listening():
            return []

        is_pending_only = (not self.nav.active) and (getattr(self.nav, "pending_route", None) is not None)
        acc_cap = self.ro.start_max_accuracy_m if is_pending_only else self.ro.max_fix_accuracy_m
        cur_loc = self.get_location_fn(acc_cap)

        if self.nav.active:
            valid_fix, _err = self.ro.validate_gps_fix(cur_loc, for_start=False)
            if not valid_fix and (now_m - self.last_waiting_gps_warning) > 10.0:
                self._emit_speech("Waiting for location.")
                self.last_waiting_gps_warning = now_m

        events = self.nav.update(
            cur_loc,
            hazard_active=False,
            heading=self.state.heading_deg if self.state.heading_reliable else None,
        )
        for ev_type, nav_msg, _allow_net in events:
            if ev_type == "align_beep":
                self._emit_beep()
            elif nav_msg:
                self._emit_speech(nav_msg)
        if self.audio_beacon is not None:
            if self.nav.active and getattr(self.nav, "beacon_enabled", True):
                wp = self.nav.get_beacon_target(lat=self.state.lat, lon=self.state.lon)
                if wp is not None:
                    self.audio_beacon.update_state(
                        active=True,
                        enabled=True,
                        user_heading=self.state.heading_deg if self.state.heading_reliable else None,
                        heading_reliable=self.state.heading_reliable,
                        user_lat=self.state.lat,
                        user_lon=self.state.lon,
                        waypoint_lat=wp["lat"],
                        waypoint_lon=wp["lon"],
                        dist_to_turn_m=wp["dist_to_turn_m"],
                        hazard_active=False,
                        speaking=bool(assistant.is_speaking or not assistant.tts_queue.empty()),
                    )
                else:
                    self.audio_beacon.update_state(active=False, enabled=getattr(self.nav, "beacon_enabled", True))
            else:
                self.audio_beacon.update_state(active=False, enabled=getattr(self.nav, "beacon_enabled", True))
        return events


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Interactive desk virtual walk tester for Jarvis navigation.")
    parser.add_argument("--start", type=str, default="Main Gate", help="Start landmark/place name or 'lat,lon' (default: Main Gate)")
    parser.add_argument("--campus", type=str, default=None, help="Active campus: 'siddaganga_mutt' (default) or 'college'")
    parser.add_argument("--heading", choices=("keyboard", "phone"), default="keyboard", help="Heading source: 'keyboard' (arrows) or 'phone' (IP Webcam /sensors.json)")
    parser.add_argument("--init-heading", type=float, default=90.0, help="Initial compass heading in degrees (keyboard mode, default: 90)")
    parser.add_argument("--noise-m", type=float, default=0.0, help="Simulated GPS jitter in meters (default: 0)")
    parser.add_argument("--accuracy", type=float, default=DEFAULT_FIX_ACCURACY_M, help="Simulated GPS accuracy in meters (default: 8)")
    parser.add_argument("--step-length", type=float, default=None, help="Step size in meters for single Up/W press (default: config step_length / 0.75)")
    parser.add_argument("--speed", type=float, default=DEFAULT_WALK_SPEED_MPS, help="Continuous walk speed in m/s while holding Up/W (default: 1.2)")
    parser.add_argument("--port", type=int, default=8081, help="GPS receiver HTTP port (default: 8081)")
    parser.add_argument("--camera", type=str, default=None, help="Phone IP Webcam base/video URL for --heading phone")
    parser.add_argument("--sensors-url", type=str, default=None, help="Direct IP Webcam /sensors.json URL override for --heading phone")
    parser.add_argument("--no-recorded-routes", action="store_true", default=False, help="Ignore routes recorded with tools/record_route.py (map only)")
    parser.add_argument("--no-mic", action="store_true", default=False, help="Disable microphone / wake-word voice listener (typed commands only)")
    parser.add_argument("--nav-only", dest="nav_only", action="store_true", default=None, help="Restrict commands to navigation (default: config nav_only)")
    parser.add_argument("--no-nav-only", dest="nav_only", action="store_false", help="Allow full command handling")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config = load_config()
    campus_files = get_campus_files(campus=getattr(args, "campus", None), config_data=config)
    nav_tuning = get_nav_tuning(config)
    active_nav_only = bool(get_nav_only(config)) if args.nav_only is None else bool(args.nav_only)
    step_len = float(args.step_length) if args.step_length else float(get_step_length(config) or DEFAULT_STEP_LENGTH_M)

    print(f"[VirtualWalk] Active campus: {campus_files['display_name']} ({campus_files['key']})")
    print("[VirtualWalk] Starting audio/TTS engine and cache check...")
    assistant.ensure_listening_beep_file(assistant.TTS_CACHE_DIR)
    assistant.ensure_critical_warning_beep_file(assistant.TTS_CACHE_DIR)
    assistant.pregenerate_tts_cache(
        assistant.build_alert_vocabulary(
            config,
            destinations_path=campus_files["destinations_file"],
            graph_path=campus_files["graph_file"],
            routes_dir=campus_files.get("routes_dir"),
        )
    )

    assistant.quit_flag = False
    tts_thread = threading.Thread(target=assistant.tts_loop, daemon=True)
    tts_thread.start()

    print(f"[VirtualWalk] Ensuring GPS receiver on port {args.port}...")
    gps_srv, started_gps = ensure_gps_receiver(port=args.port, filename=GPS_FILENAME, print_urls=False)
    sanitize_gps_file(filename=GPS_FILENAME)
    if started_gps:
        print(f"[VirtualWalk] Started GPS receiver on http://127.0.0.1:{args.port} -> {GPS_FILENAME}")
    else:
        print(f"[VirtualWalk] Reusing existing GPS receiver on port {args.port} -> {GPS_FILENAME}")

    hazard_db = HazardDatabase()
    ro = RouteOptimizer(
        hazard_db,
        osm_file=campus_files["osm_file"],
        graph_json_file=campus_files["graph_file"],
        campus_name=campus_files["display_name"],
        max_fix_accuracy_m=nav_tuning["gps_max_accuracy_m"],
        start_max_accuracy_m=nav_tuning["gps_start_max_accuracy_m"],
    )
    navigator = TurnByTurnNavigator(
        ro,
        step_length=step_len,
        destinations_path=campus_files["destinations_file"],
        arrival_radius_m=nav_tuning["arrival_radius_m"],
        turn_now_distance_m=nav_tuning["turn_now_distance_m"],
        water_caution_radius_m=nav_tuning["water_caution_radius_m"],
        recorded_routes_dir=None if args.no_recorded_routes else campus_files.get("routes_dir"),
    )

    start_lat, start_lon, start_label = resolve_start_position(
        args.start,
        route_optimizer=ro,
        destinations_path=campus_files["destinations_file"],
        campus_graph_path=campus_files["graph_file"],
    )
    print(f"[VirtualWalk] Start location: {start_label} ({start_lat:.6f}, {start_lon:.6f})")

    heading_provider = None
    if args.heading == "phone":
        cam_url = args.camera or config.get("camera_url", "")
        if args.sensors_url and not args.camera:
            cam_url = args.sensors_url
        heading_provider = HeadingProvider(camera_url=cam_url, adb_path=_find_adb_path())
        if args.sensors_url:
            heading_provider.sensors_url = str(args.sensors_url).strip()
        heading_provider.probe_startup_source()
        heading_provider.start()

    state = VirtualWalkerState(
        lat=start_lat,
        lon=start_lon,
        heading_deg=args.init_heading,
        heading_mode=args.heading,
        step_length=step_len,
        walk_speed_mps=args.speed,
        noise_m=args.noise_m,
        accuracy_m=args.accuracy,
    )

    cmd_queue = queue.Queue()
    voice_engine = None
    voice_status = "Off"
    if not args.no_mic:
        try:
            nav_grammar, nav_whisper_prompt = build_nav_command_grammar(
                campus_files["destinations_file"],
                campus_name=campus_files["display_name"],
            )
            voice_engine = VoiceEngine(
                wake_engine=get_wake_engine(config),
                wake_keyword=get_wake_keyword(config),
                vosk_model_dir=get_vosk_model_dir(config),
                vosk_grammar=get_vosk_grammar(config),
                vosk_debounce_s=get_vosk_debounce_s(config),
                whisper_chunk_s=get_whisper_chunk_s(config),
                picovoice_key=get_picovoice_key(config),
                porcupine_sensitivity=get_porcupine_sensitivity(config),
                wake_phrase=get_wake_phrase(config),
                wake_model_path=get_wake_model_path(config),
                fallback_to_bundled=get_wake_fallback_enabled(config),
                wake_threshold=get_wake_threshold(config),
                microphone=config.get("microphone", "auto"),
                vad_min_rms=get_vad_min_rms(config),
                command_grammar=nav_grammar if active_nav_only else None,
                whisper_initial_prompt=nav_whisper_prompt,
                nav_only=active_nav_only,
                on_mic_error=lambda _err: assistant.speak("Microphone not available.", allow_network=False),
                on_empty_command=lambda: assistant.speak("I didn't catch that.", allow_network=False),
                is_tts_busy_fn=lambda: (assistant.is_speaking or not assistant.tts_queue.empty()),
                clear_tts_fn=assistant.prepare_tts_for_wake,
                on_listening_state_change=assistant.set_voice_listening,
            )

            def _on_voice(text=""):
                cmd = str(text or "").strip()
                if not cmd:
                    return
                tx_info = getattr(voice_engine, "last_transcript_info", None) or {}
                print(f"[Voice] {cmd}")
                assistant.drop_non_hazard_tts()
                cmd_queue.put(({"text": cmd, "confidence": tx_info.get("confidence")}, True))

            voice_engine.start_listening_for_wakeword(_on_voice)
            voice_status = voice_engine.display_phrase
        except Exception as exc:
            print(f"[VirtualWalk] Voice listener unavailable (continuing with typed commands): {exc}")
            voice_engine = None
            voice_status = "Unavailable"

    def _stdin_reader():
        while not assistant.quit_flag:
            try:
                line = sys.stdin.readline()
            except Exception:
                break
            if not line:
                time.sleep(0.2)
                continue
            txt = line.strip()
            if not txt:
                continue
            if txt.lower() in ("quit", "exit"):
                assistant.quit_flag = True
                break
            cmd_queue.put((txt, False))

    threading.Thread(target=_stdin_reader, daemon=True).start()

    audio_beacon = AudioBeacon()
    audio_beacon.start()
    runner = VirtualWalkRunner(
        route_optimizer=ro,
        navigator=navigator,
        walker_state=state,
        gps_post_url=f"http://127.0.0.1:{args.port}/",
        gps_filename=GPS_FILENAME,
        nav_only=active_nav_only,
        heading_provider=heading_provider,
        voice_engine=voice_engine,
        audio_beacon=audio_beacon,
    )
    renderer = MapRenderer(
        campus_graph_path=campus_files["graph_file"],
        destinations_path=campus_files["destinations_file"],
        route_optimizer=ro,
    )

    # Seed initial fix immediately so route requests have a live fix right away
    runner.post_current_fix(force=True)
    wake_display = voice_engine.display_phrase if voice_engine is not None else "Jarvis"
    print("\n" + "=" * 68)
    print(f"VIRTUAL WALK READY | Start: {start_label} | Heading mode: {args.heading} | Noise: {args.noise_m:.1f}m")
    print(f"Map controls : Focus map window -> Up/W step 0.75m (hold 1.2m/s), Left/Right turn 15 deg, Q quit")
    print(f"Typed input  : Type commands here ('take me to library', 'where am i', 'how far', 'yes', 'no', 'stop navigation', 'quit')")
    if voice_engine is not None:
        print(f"Voice input  : Say '{wake_display}' then command")
    print("=" * 68 + "\n")
    assistant.speak("Jarvis online.", allow_network=False)

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_TITLE, renderer.width, renderer.height)

    prev_tick = time.monotonic()
    hold_up_since = None
    last_turn_repeat = 0.0
    was_moving = False

    try:
        while not assistant.quit_flag:
            now_m = time.monotonic()
            dt = min(0.2, max(0.0, now_m - prev_tick))
            prev_tick = now_m

            raw_key = cv2.waitKeyEx(30)
            action = decode_key(raw_key)
            if action == "quit":
                assistant.quit_flag = True
                break

            held = _poll_windows_hold_keys(WINDOW_TITLE)
            moving_now = False

            if "up" in held:
                moving_now = True
                if hold_up_since is None:
                    hold_up_since = now_m
                    state.step_once(now=now_m)
                    runner.post_current_fix(force=True, now=now_m)
                elif (now_m - hold_up_since) >= HOLD_WALK_DELAY_SEC:
                    state.step_continuous(dt, now=now_m)
                    runner.post_current_fix(force=False, now=now_m)
            else:
                if hold_up_since is not None:
                    hold_up_since = None
                    if was_moving:
                        runner.post_current_fix(force=True, now=now_m)
                if action == "up":
                    moving_now = True
                    state.step_once(now=now_m)
                    runner.post_current_fix(force=True, now=now_m)

            was_moving = moving_now

            # Left / Right turning (15 deg in keyboard mode)
            if action == "left":
                state.turn(-KEY_TURN_STEP_DEG)
                last_turn_repeat = now_m
            elif action == "right":
                state.turn(KEY_TURN_STEP_DEG)
                last_turn_repeat = now_m
            elif held.intersection({"left", "right"}) and (now_m - last_turn_repeat) >= 0.22:
                if "left" in held:
                    state.turn(-KEY_TURN_STEP_DEG)
                elif "right" in held:
                    state.turn(KEY_TURN_STEP_DEG)
                last_turn_repeat = now_m

            # 1 Hz GPS heartbeat even while stationary (matches real outdoor 1 Hz fixes)
            runner.post_current_fix(force=False, now=now_m)

            # Process queued typed / voice commands
            while not cmd_queue.empty():
                payload, from_voice = cmd_queue.get_nowait()
                runner.handle_command_item(payload, from_voice=from_voice, now=now_m)

            # Poll TurnByTurnNavigator + HeadingProvider
            runner.step_navigation(now=now_m)

            # Render live campus map + status HUD
            cur_loc = get_best_recent_location(filename=GPS_FILENAME, max_accuracy_m=ro.start_max_accuracy_m)
            gps_ok, _ = ro.validate_gps_fix(cur_loc, for_start=True)
            status_info = compute_nav_status(navigator, state)
            frame = renderer.render(state, navigator, status_info, gps_ok=gps_ok, voice_status=voice_status)
            cv2.imshow(WINDOW_TITLE, frame)
    except KeyboardInterrupt:
        assistant.quit_flag = True
    finally:
        assistant.quit_flag = True
        navigator.stop()
        audio_beacon.stop()
        if voice_engine is not None:
            voice_engine.stop()
        if heading_provider is not None:
            heading_provider.stop()
        if gps_srv is not None:
            try:
                gps_srv.shutdown()
            except Exception:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
