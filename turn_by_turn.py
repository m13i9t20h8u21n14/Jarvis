import csv
import glob
import json
import os
import re
import time
from datetime import datetime

from rapidfuzz import fuzz
from shapely.geometry import LineString, Point

try:
    from config_manager import get_nav_tuning as _get_nav_tuning
except ImportError:
    _get_nav_tuning = None

from route_optimizer import (
    DEFAULT_STEP_LENGTH_M,
    MAX_FIX_ACCURACY_M,
    MAX_FIX_AGE_SEC,
    RouteOptimizer,
)
from turn_by_turn_core import (
    DEFAULT_UNMATCHED_LOG_PATH,
    NO_CONFIRM_WORDS,
    VOICE_CONFIDENCE_THRESHOLD,
    YES_CONFIRM_WORDS,
    double_metaphone,
    log_unmatched_command,
    match_destination_detailed,
    phonetic_match_score,
)


NAV_LOG_HEADERS = ["timestamp", "lat", "lon", "accuracy", "speed", "event_type", "spoken_text", "session_id"]


def normalize_spoken_name(name):
    """Normalize ALL-CAPS or lowercase OSM names into natural Title Case."""
    if not name:
        return ""
    s = " ".join(str(name).strip().split())
    if s.isupper() or s.islower():
        return s.title()
    return s


def format_road_name(raw_name):
    """Return clean Title-Cased road name, or None for unnamed/empty segments."""
    if not raw_name:
        return None
    if isinstance(raw_name, list):
        raw_name = raw_name[0] if raw_name else ""
    s = " ".join(str(raw_name).strip().split())
    if not s or s.lower() == "unnamed":
        return None
    if s.isupper() or s.islower():
        return s.title()
    return s


def classify_manoeuvre(delta_deg):
    """
    Classify bearing change delta_deg in [-180, 180]:
    < 30 deg -> None (straight), 30..150 -> turn left/right, > 150 -> U-turn.
    """
    abs_d = abs(delta_deg)
    if abs_d < 30.0:
        return None
    if abs_d > 150.0:
        return "make a U-turn"
    return "turn right" if delta_deg > 0 else "turn left"


def load_destinations(json_path="destinations.json", route_optimizer: RouteOptimizer = None):
    """Load destinations.json and attach OSM target coordinates & entrance status."""
    entries = []
    raw_list = []
    if json_path and os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_list = data.get("destinations", []) if isinstance(data, dict) else data

    osm_lookup = {}
    if route_optimizer is not None:
        for k, v in (route_optimizer.destinations or {}).items():
            osm_lookup[k.lower()] = v
        for k, v in (getattr(route_optimizer, "landmarks", {}) or {}).items():
            osm_lookup[k.lower()] = v

    for item in raw_list:
        osm_name = item["osm_name"].strip()
        spoken_name = item.get("spoken_name") or normalize_spoken_name(osm_name)
        aliases = [a.strip().lower() for a in item.get("aliases", []) if a.strip()]
        vosk_aliases = [a.strip().lower() for a in item.get("vosk_aliases", []) if a.strip()]
        osm_info = osm_lookup.get(osm_name.lower(), {})
        lat = item.get("lat", osm_info.get("lat"))
        lon = item.get("lon", osm_info.get("lon"))
        has_ent = item.get("has_entrance", osm_info.get("has_entrance", False))
        is_water = (item.get("natural") == "water") or bool(osm_info.get("is_water", False))
        if lat is None or lon is None:
            continue
        # For natural=water destinations, target strictly the nearest point on the road network
        if is_water and route_optimizer is not None and route_optimizer.graph is not None:
            snap = route_optimizer._snap_to_nearest_edge(float(lat), float(lon))
            if snap is not None:
                lat, lon = snap["lat"], snap["lon"]
        entries.append({
            "osm_name": osm_name,
            "spoken_name": spoken_name,
            "type": item.get("type", "building"),
            "is_water": is_water,
            "aliases": aliases,
            "vosk_aliases": vosk_aliases,
            "lat": float(lat),
            "lon": float(lon),
            "has_entrance": bool(has_ent),
        })

    # Include any OSM destination missing from JSON with normalized spoken name
    known_osm = {e["osm_name"].lower() for e in entries}
    for key_lower, v in osm_lookup.items():
        if key_lower not in known_osm and (v.get("type", "building") == "building" or v.get("is_water")):
            sn = normalize_spoken_name(v["name"])
            is_w = bool(v.get("is_water", False))
            vlat, vlon = float(v["lat"]), float(v["lon"])
            if is_w and route_optimizer is not None and route_optimizer.graph is not None:
                snap = route_optimizer._snap_to_nearest_edge(vlat, vlon)
                if snap is not None:
                    vlat, vlon = snap["lat"], snap["lon"]
            entries.append({
                "osm_name": v["name"],
                "spoken_name": sn,
                "type": v.get("type", "building"),
                "is_water": is_w,
                "aliases": [sn.lower()],
                "lat": vlat,
                "lon": vlon,
                "has_entrance": bool(v.get("has_entrance", False)),
            })

    return entries


def match_destination(query, destinations, threshold=80.0, ambiguity_margin=8.0):
    """
    Fuzzy + Double Metaphone destination matcher.
    Returns ('match', dest_dict), ('ambiguous', (dest_a, dest_b)), or ('none', None).
    """
    status, match, _meta = match_destination_detailed(
        query,
        destinations,
        threshold=threshold,
        ambiguity_margin=ambiguity_margin,
    )
    return status, match


class NavLogger:
    """Session-rotated CSV navigation logger writing logs/nav_log.csv."""

    DEFAULT_LOG_PATH = os.path.join("logs", "nav_log.csv")
    MAX_ROTATED_FILES = 20

    def __init__(self, log_path=None, max_rotated=MAX_ROTATED_FILES, rotate=True, session_id=None):
        self.log_path = log_path or self.DEFAULT_LOG_PATH
        self.max_rotated = int(max_rotated)
        self.rotate = bool(rotate)
        self.session_id = session_id or datetime.now().strftime("%Y%m%d_%H%M%S")

        parent = os.path.dirname(os.path.abspath(self.log_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        if self.rotate:
            self._rotate_existing()

        # Append without rewriting header only when reusing a non-empty log (rotate=False).
        if not self.rotate and self._has_data_rows(self.log_path):
            return

        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(NAV_LOG_HEADERS)

    @staticmethod
    def _has_data_rows(path):
        """Return True if path exists and contains at least one non-empty row after the header."""
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return False
        try:
            with open(path, "r", newline="", encoding="utf-8") as f:
                rows = [r for r in csv.reader(f) if any(cell.strip() for cell in r)]
            return len(rows) > 1
        except OSError:
            return False

    @staticmethod
    def _rotated_sort_key(path, stem_name, ext):
        """Order rotated files chronologically even when timestamps tie."""
        name = os.path.basename(path)
        prefix = f"{stem_name}_"
        ts_val = ""
        suffix_idx = 0
        if name.startswith(prefix) and name.endswith(ext):
            middle = name[len(prefix):len(name) - len(ext)] if ext else name[len(prefix):]
            m = re.match(r"^(\d{8}_\d{6})(?:_(\d+))?$", middle)
            if m:
                ts_val = m.group(1)
                suffix_idx = int(m.group(2)) if m.group(2) else 0
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            mtime = 0.0
        return (ts_val, suffix_idx, mtime, name)

    def _prune_rotated(self):
        if self.max_rotated < 0:
            return
        stem, ext = os.path.splitext(self.log_path)
        stem_name = os.path.basename(stem)
        candidates = glob.glob(f"{glob.escape(stem)}_*{ext}")
        candidates.sort(key=lambda p: self._rotated_sort_key(p, stem_name, ext), reverse=True)
        for stale in candidates[self.max_rotated:]:
            try:
                os.remove(stale)
            except OSError:
                pass

    def _rotate_existing(self):
        if not self._has_data_rows(self.log_path):
            return
        stem, ext = os.path.splitext(self.log_path)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rotated = f"{stem}_{ts}{ext}"
        idx = 1
        while os.path.exists(rotated):
            rotated = f"{stem}_{ts}_{idx}{ext}"
            idx += 1
        os.replace(self.log_path, rotated)
        self._prune_rotated()

    def log(self, event_type, spoken_text, loc=None, timestamp=None):
        ts_str = timestamp or datetime.now().isoformat(timespec="milliseconds")
        lat = lon = acc = spd = ""
        if loc is not None:
            fix = loc.fix if hasattr(loc, "fix") else (loc if isinstance(loc, dict) else loc[0])
            if isinstance(fix, dict):
                lat = fix.get("lat", "")
                lon = fix.get("lon", "")
                acc = fix.get("accuracy", "")
                spd = fix.get("speed", "")
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([ts_str, lat, lon, acc, spd, event_type, spoken_text, self.session_id])


class TurnByTurnNavigator:
    """
    Campus voice-guided turn-by-turn navigation state machine.
    Handles destinations.json matching, manoeuvre generation, GPS heading,
    stationary repeat, 15m off-route recalculation, geofence hysteresis,
    end-of-road entrance guidance, arrival detection, and hazard arbitration.
    """

    OFF_ROUTE_DIST_M = 15.0
    OFF_ROUTE_CONSECUTIVE = 3
    ARRIVAL_RADIUS_M = 10.0
    WATER_CAUTION_RADIUS_M = 25.0
    WATER_EARLY_WARN_DIST_M = 40.0
    WATER_EARLY_WARN_MSG = "Water tank ahead in about 20 steps, slow down."
    TURN_NOW_DISTANCE_M = 7.0
    PRE_TURN_MIN_STEPS = 5.0
    PRE_TURN_MAX_STEPS = 22.0
    NOW_TURN_MAX_STEPS = round(TURN_NOW_DISTANCE_M / DEFAULT_STEP_LENGTH_M, 2)
    STRAIGHT_INTERVAL_STEPS = 40.0
    STATIONARY_TIMEOUT_SEC = 20.0
    STATIONARY_MOVE_THRESHOLD_M = 2.5
    MIN_NAV_SPEECH_INTERVAL_SEC = 4.0
    PENDING_ROUTE_TIMEOUT_SEC = 60.0

    def __init__(
        self,
        route_optimizer: RouteOptimizer,
        step_length=DEFAULT_STEP_LENGTH_M,
        destinations_path="destinations.json",
        log_path=os.path.join("logs", "nav_log.csv"),
        arrival_radius_m=None,
        turn_now_distance_m=None,
        water_caution_radius_m=None,
        unmatched_log_path=DEFAULT_UNMATCHED_LOG_PATH,
    ):
        self.ro = route_optimizer
        self.step_length = float(step_length) if step_length else DEFAULT_STEP_LENGTH_M
        tuning = _get_nav_tuning() if _get_nav_tuning is not None else {}
        self.arrival_radius_m = float(
            arrival_radius_m
            if arrival_radius_m is not None
            else tuning.get("arrival_radius_m", self.ARRIVAL_RADIUS_M)
        )
        self.water_caution_radius_m = float(
            water_caution_radius_m
            if water_caution_radius_m is not None
            else tuning.get("water_caution_radius_m", self.WATER_CAUTION_RADIUS_M)
        )
        self.turn_now_distance_m = float(
            turn_now_distance_m
            if turn_now_distance_m is not None
            else tuning.get("turn_now_distance_m", self.TURN_NOW_DISTANCE_M)
        )
        self.now_turn_max_steps = self.turn_now_distance_m / self.step_length
        self.destinations = load_destinations(destinations_path, route_optimizer=self.ro)
        self.logger = NavLogger(log_path=log_path)
        self.unmatched_log_path = unmatched_log_path or DEFAULT_UNMATCHED_LOG_PATH

        self.active = False
        self.current_dest = None
        self.route_details = None
        self.route_line_proj = None
        self.total_road_m = 0.0
        self.turn_events = []
        self.next_turn_idx = 0

        self.current_heading = None
        self.last_instruction = None
        self.pending_instruction = None
        self.pending_repeat_after_hazard = False
        self.last_nav_speak_time = -999.0
        self.last_straight_m = 0.0
        self.last_leg_spoken = False
        self.water_early_warn_spoken = False
        self.off_route_streak = 0
        self._last_fix_key = None

        self.anchor_pos = None
        self.anchor_time = None
        self.stationary_repeated = False
        self.pending_disambiguation = None
        self.pending_confirmation = None
        self.pending_route = None

    @staticmethod
    def _extract_fix(loc):
        if loc is None:
            return None, None
        if isinstance(loc, dict):
            return loc, loc.get("age", 0.0)
        if hasattr(loc, "fix") and hasattr(loc, "age"):
            return loc.fix, loc.age
        if isinstance(loc, (tuple, list)) and len(loc) == 2 and isinstance(loc[0], dict):
            return loc[0], loc[1]
        return None, None

    def _build_turn_events(self, route_details):
        segments = route_details.get("segments", [])
        events = []
        cum_dist = 0.0
        for i in range(len(segments) - 1):
            seg_in = segments[i]
            seg_out = segments[i + 1]
            cum_dist += float(seg_in["length_m"])
            b_in = seg_in.get("exit_bearing", seg_in["bearing"])
            b_out = seg_out.get("entry_bearing", seg_out["bearing"])
            delta = (b_out - b_in + 180.0) % 360.0 - 180.0
            manoeuvre = classify_manoeuvre(delta)
            if manoeuvre is None:
                continue
            onto_name = format_road_name(seg_out.get("name"))
            action = f"{manoeuvre} onto {onto_name}" if onto_name else manoeuvre
            action_cap = action[0].upper() + action[1:]
            events.append({
                "node_idx": i + 1,
                "dist_m": cum_dist,
                "manoeuvre": manoeuvre,
                "onto_name": onto_name,
                "action": action,
                "action_cap": action_cap,
                "warned_20": False,
                "warned_now": False,
            })
        return events

    def _plan_route(self, lat, lon, dest):
        details = self.ro.calculate_route_details(
            lat,
            lon,
            dest["osm_name"],
            step_length=self.step_length,
            target_coords=(dest["lat"], dest["lon"]),
            spoken_name=dest["spoken_name"],
            user_heading=self.current_heading,
            is_water=dest.get("is_water", False),
        )
        if details is None:
            return False

        self.route_details = details
        poly_pts = details.get("polyline_coords") or [
            (details["network_end_lat"], details["network_end_lon"])
        ]
        proj_pts = [self.ro._to_metric_crs.transform(px_lon, px_lat) for px_lat, px_lon in poly_pts]
        self.route_line_proj = LineString(proj_pts) if len(proj_pts) >= 2 else Point(proj_pts[0]).buffer(0.1)
        self.total_road_m = float(self.route_line_proj.length) if len(proj_pts) >= 2 else float(details["road_distance_m"])
        self.turn_events = self._build_turn_events(details)
        self.next_turn_idx = 0
        self.last_straight_m = 0.0
        self.last_leg_spoken = False
        self.water_early_warn_spoken = False
        self.off_route_streak = 0
        return True

    def start_route(self, dest, loc, now=None):
        """Start campus turn-by-turn navigation to resolved destination (queues pending_route up to 60 s if no GPS)."""
        now_ts = time.time() if now is None else float(now)
        best_loc = self.ro.select_best_recent_fix(loc, for_start=True) if hasattr(self.ro, "select_best_recent_fix") else loc
        try:
            valid, err = self.ro.validate_gps_fix(best_loc, for_start=True)
        except TypeError:
            valid, err = self.ro.validate_gps_fix(best_loc)
        if not valid:
            self.pending_route = {
                "dest": dest,
                "requested_at": now_ts,
                "expires_at": now_ts + self.PENDING_ROUTE_TIMEOUT_SEC,
            }
            self.logger.log("instruction", "Waiting for GPS.", loc=loc)
            return False, ["Waiting for GPS."]

        self.pending_route = None
        fix, _age = self._extract_fix(best_loc)
        lat = float(fix["lat"])
        lon = float(fix["lon"])
        if not self.ro.is_inside_start_geofence(lat, lon):
            msg = (
                self.ro.format_outside_geofence_message(lat, lon)
                if hasattr(self.ro, "format_outside_geofence_message")
                else "Navigation is only available inside Siddaganga Mutt."
            )
            self.logger.log("instruction", msg, loc=best_loc)
            return False, [msg]

        if fix.get("speed") is not None and float(fix["speed"]) > 0.5 and fix.get("bearing") is not None:
            self.current_heading = float(fix["bearing"]) % 360.0

        if not self._plan_route(lat, lon, dest):
            return False, ["I don't know that place."]

        self.active = True
        self.ro.nav_active = True
        self.ro.outside_streak = 0
        self.ro._last_checked_fix_key = (fix.get("received_at"), fix.get("phone_time"))
        self.current_dest = dest
        self.anchor_pos = (lat, lon)
        self.anchor_time = now_ts
        self.stationary_repeated = False
        self.pending_repeat_after_hazard = False
        self._last_fix_key = (fix.get("received_at"), fix.get("phone_time"))

        total_m = self.total_road_m + float(self.route_details["last_leg_m"])
        total_steps = max(1, int(round(total_m / self.step_length)))
        start_msg = f"{dest['spoken_name']}. {total_steps} steps. Starting."
        self.last_instruction = start_msg
        self.pending_instruction = start_msg
        self.last_nav_speak_time = now_ts
        self.logger.log("instruction", start_msg, loc=best_loc)
        return True, [start_msg]

    def stop(self):
        self.active = False
        self.ro.stop_navigation()
        self.current_dest = None
        self.route_details = None
        self.route_line_proj = None
        self.turn_events = []
        self.pending_repeat_after_hazard = False
        self.pending_disambiguation = None
        self.pending_confirmation = None
        self.pending_route = None

    def _begin_route_or_confirm(self, match, loc, now, heard_text, voice_confidence, is_exact):
        """
        Enforce confirmation rules before starting a route:
          - Kalyani (is_water=True) ALWAYS asks for yes/no confirmation regardless of confidence.
          - Exact match AND voice confidence >= 0.8 (or non-voice text None) starts immediately.
          - Otherwise ask "Did you mean <place>? Say yes or no."
        """
        is_water = bool(match.get("is_water"))
        conf_ok = (voice_confidence is None) or (float(voice_confidence) >= VOICE_CONFIDENCE_THRESHOLD)
        if is_water or (not is_exact) or (not conf_ok):
            self.pending_confirmation = {
                "dest": match,
                "heard_text": heard_text,
                "best_guess": match["spoken_name"],
                "confidence": voice_confidence,
            }
            msg = f"Did you mean {match['spoken_name']}? Say yes or no."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]
        _ok, msgs = self.start_route(match, loc, now=now)
        return True, msgs

    def handle_command(self, text, loc=None, now=None, voice_confidence=None):
        """
        Parse local navigation voice/text command before Gemini.
        Returns (handled: bool, spoken_messages: list[str]).
        """
        q = " ".join(str(text).lower().strip().split())
        if not q:
            return False, []

        # -1. Pending Yes/No confirmation ("Did you mean <place>? Say yes or no.")
        if self.pending_confirmation is not None:
            conf_ctx = self.pending_confirmation
            dest = conf_ctx["dest"]
            clean_ans = q.strip(".?! ")
            if clean_ans in YES_CONFIRM_WORDS or re.search(r"\b(yes|yeah|yep|confirm|correct)\b", clean_ans):
                self.pending_confirmation = None
                self.logger.log("command", text, loc=loc)
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no="yes",
                    log_path=self.unmatched_log_path,
                )
                _ok, msgs = self.start_route(dest, loc, now=now)
                return True, msgs
            if clean_ans in NO_CONFIRM_WORDS or re.search(r"\b(no|nope|cancel|wrong)\b", clean_ans):
                self.pending_confirmation = None
                self.logger.log("command", text, loc=loc)
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no="no",
                    log_path=self.unmatched_log_path,
                )
                msg = "Say the place name again."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if re.search(r"\b(take\s+me\s+to|go\s+to|navigate\s+to|guide\s+me\s+to|stop\s+navigation|list\s+places|where\s+am\s+i|how\s+far)\b", q):
                self.pending_confirmation = None
            else:
                log_unmatched_command(
                    conf_ctx["heard_text"],
                    best_guess=conf_ctx["best_guess"],
                    confidence=conf_ctx["confidence"],
                    yes_no=clean_ans,
                    log_path=self.unmatched_log_path,
                )
                msg = f"Did you mean {dest['spoken_name']}? Say yes or no."
                return True, [msg]

        # 0. Disambiguation reply ("Did you mean A or B?")
        if self.pending_disambiguation is not None:
            cand_a, cand_b = self.pending_disambiguation
            self.pending_disambiguation = None
            status, match, _meta = match_destination_detailed(q, [cand_a, cand_b], threshold=70.0, ambiguity_margin=5.0)
            if status == "match" and match is not None:
                self.logger.log("command", text, loc=loc)
                if match.get("is_water") or (voice_confidence is not None and float(voice_confidence) < VOICE_CONFIDENCE_THRESHOLD):
                    return self._begin_route_or_confirm(match, loc, now, text, voice_confidence, True)
                _ok, msgs = self.start_route(match, loc, now=now)
                return True, msgs
            if "first" in q:
                self.logger.log("command", text, loc=loc)
                _ok, msgs = self.start_route(cand_a, loc, now=now)
                return True, msgs
            if "second" in q:
                self.logger.log("command", text, loc=loc)
                _ok, msgs = self.start_route(cand_b, loc, now=now)
                return True, msgs

        # 1. Stop navigation
        if re.search(r"\bstop\s+navigation\b", q):
            self.logger.log("command", text, loc=loc)
            self.stop()
            msg = "Navigation stopped."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 2. Repeat last instruction
        if re.search(r"\brepeat(\s+(that|the\s+instruction|last\s+instruction|instruction|please))?\b", q):
            self.logger.log("command", text, loc=loc)
            msg = self.last_instruction if (self.active and self.last_instruction) else "No active navigation."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 3. List places
        if re.search(r"\blist\s+places\b", q):
            self.logger.log("command", text, loc=loc)
            names = ", ".join(d["spoken_name"] for d in self.destinations)
            msg = f"Campus destinations are: {names}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 4. Where am I
        if re.search(r"\bwhere\s+am\s+i\b", q):
            self.logger.log("command", text, loc=loc)
            valid, err = self.ro.validate_gps_fix(loc)
            if not valid:
                return True, [err]
            fix, _age = self._extract_fix(loc)
            lat, lon = float(fix["lat"]), float(fix["lon"])
            nearest = min(
                self.destinations,
                key=lambda d: self.ro.haversine(lat, lon, d["lat"], d["lon"]),
            )
            dist_m = self.ro.haversine(lat, lon, nearest["lat"], nearest["lon"])
            steps = max(0, int(round(dist_m / self.step_length)))
            step_word = "step" if steps == 1 else "steps"
            msg = f"You are {steps} {step_word} from {nearest['spoken_name']}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 4b. How far (remaining steps along active route)
        if re.search(r"\bhow\s+far\b", q):
            self.logger.log("command", text, loc=loc)
            if not self.active or not self.current_dest or not self.route_details:
                msg = "No active navigation."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            rem_total_m = self.total_road_m + float(self.route_details.get("last_leg_m", 0.0))
            valid, _err = self.ro.validate_gps_fix(loc)
            if valid and self.route_line_proj is not None:
                fix, _age = self._extract_fix(loc)
                mx, my = self.ro._to_metric_crs.transform(float(fix["lon"]), float(fix["lat"]))
                prog_m = float(self.route_line_proj.project(Point(mx, my)))
                rem_total_m = max(0.0, self.total_road_m - prog_m) + float(self.route_details.get("last_leg_m", 0.0))
            rem_steps = max(1, int(round(rem_total_m / self.step_length)))
            step_word = "step" if rem_steps == 1 else "steps"
            msg = f"{rem_steps} {step_word} to {self.current_dest['spoken_name']}."
            self.logger.log("instruction", msg, loc=loc)
            return True, [msg]

        # 5. Explicit destination navigation commands only (do not hijack "find ..." or general questions)
        nav_match = re.search(
            r"\b(take\s+me\s+to|go\s+to|navigate\s+to|guide\s+me\s+to)\s+(the\s+)?(.+)",
            q,
        )
        if nav_match:
            self.logger.log("command", text, loc=loc)
            query_place = nav_match.group(3).strip(".?! ")
            status, match, meta = match_destination_detailed(
                query_place,
                self.destinations,
                threshold=80.0,
                ambiguity_margin=8.0,
            )
            if status == "none":
                log_unmatched_command(
                    text,
                    best_guess=meta.get("best_guess", ""),
                    confidence=voice_confidence,
                    yes_no="",
                    log_path=self.unmatched_log_path,
                )
                msg = "I don't know that place."
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]
            if status == "ambiguous":
                cand_a, cand_b = match
                self.pending_disambiguation = (cand_a, cand_b)
                msg = f"Did you mean {cand_a['spoken_name']} or {cand_b['spoken_name']}?"
                self.logger.log("instruction", msg, loc=loc)
                return True, [msg]

            return self._begin_route_or_confirm(match, loc, now, text, voice_confidence, meta.get("exact", False))

        return False, []

    def on_hazard_spoken(self, hazard_text, loc=None):
        """Log a spoken hazard and mark active navigation to repeat pending instruction afterwards."""
        self.logger.log("hazard", hazard_text, loc=loc)
        if self.active and (self.pending_instruction or self.last_instruction):
            self.pending_repeat_after_hazard = True

    def update(self, loc, now=None, hazard_active=False):
        """
        Advance turn-by-turn navigation on incoming GPS state, or auto-start a pending route
        when the first valid GPS fix arrives (timing out after 60 s).
        Returns list of (event_type, spoken_text, allow_network) tuples to speak.
        """
        now_ts = time.time() if now is None else float(now)

        if not self.active and self.pending_route is not None:
            pending = self.pending_route
            if now_ts >= float(pending["expires_at"]):
                self.pending_route = None
                msg = "GPS signal too weak. Move to open sky and try again."
                self.logger.log("instruction", msg, loc=loc)
                return [("instruction", msg, False)]

            best_loc = self.ro.select_best_recent_fix(loc, for_start=True) if hasattr(self.ro, "select_best_recent_fix") else loc
            try:
                valid_start, _err = self.ro.validate_gps_fix(best_loc, for_start=True)
            except TypeError:
                valid_start, _err = self.ro.validate_gps_fix(best_loc)
            if valid_start:
                dest = pending["dest"]
                self.pending_route = None
                _ok, msgs = self.start_route(dest, best_loc, now=now_ts)
                self.pending_route = None
                return [("start", m, False) for m in msgs]
            return []

        if not self.active or self.current_dest is None:
            return []

        best_loc = self.ro.select_best_recent_fix(loc, for_start=False) if hasattr(self.ro, "select_best_recent_fix") else loc

        # 1. Campus geofence hysteresis check
        stop_msg = self.ro.check_navigation_geofence(best_loc)
        if stop_msg:
            self.stop()
            self.logger.log("instruction", stop_msg, loc=best_loc)
            return [("instruction", stop_msg, True)]

        try:
            valid, _err = self.ro.validate_gps_fix(best_loc, for_start=False)
        except TypeError:
            valid, _err = self.ro.validate_gps_fix(best_loc)
        if not valid:
            return []

        fix, _age = self._extract_fix(best_loc)
        lat = float(fix["lat"])
        lon = float(fix["lon"])
        fix_key = (fix.get("received_at"), fix.get("phone_time"))
        is_new_fix = (fix_key == (None, None)) or (fix_key != self._last_fix_key)
        self._last_fix_key = fix_key

        # 2. Heading update only when speed > 0.5 m/s
        spd = fix.get("speed")
        brg = fix.get("bearing")
        if spd is not None and float(spd) > 0.5 and brg is not None:
            self.current_heading = float(brg) % 360.0

        # 3. Stationary tracking (repeat current instruction once after 20s without movement)
        if self.anchor_pos is None:
            self.anchor_pos = (lat, lon)
            self.anchor_time = now_ts
            self.stationary_repeated = False
        else:
            moved_m = self.ro.haversine(self.anchor_pos[0], self.anchor_pos[1], lat, lon)
            if moved_m >= self.STATIONARY_MOVE_THRESHOLD_M:
                self.anchor_pos = (lat, lon)
                self.anchor_time = now_ts
                self.stationary_repeated = False

        # 4. Arrival / water caution check (water features use separate water_caution_radius_m)
        is_water = bool(self.current_dest.get("is_water"))
        dest_lat = float((self.route_details or {}).get("target_lat", self.current_dest["lat"]))
        dest_lon = float((self.route_details or {}).get("target_lon", self.current_dest["lon"]))
        dist_to_dest_m = self.ro.haversine(lat, lon, dest_lat, dest_lon)
        stop_radius_m = self.water_caution_radius_m if is_water else self.arrival_radius_m
        if dist_to_dest_m <= stop_radius_m:
            if is_water:
                arr_msg = f"You are near {self.current_dest['spoken_name']}. Caution: water tank ahead. Stop here."
                self.logger.log("arrival", arr_msg, loc=loc)
                self.stop()
                return [("arrival", arr_msg, True)]
            if self.last_leg_spoken or float((self.route_details or {}).get("last_leg_m", 0.0)) > self.arrival_radius_m:
                arr_msg = f"You have arrived at {self.current_dest['spoken_name']}."
                self.logger.log("arrival", arr_msg, loc=loc)
                self.stop()
                return [("arrival", arr_msg, True)]

        # Wait if hazard speech/alert is active; hazard always comes first
        if hazard_active:
            return []

        # 5. Route projection & off-route check (> 15 m for 3 consecutive fixes)
        mx, my = self.ro._to_metric_crs.transform(lon, lat)
        pt_proj = Point(mx, my)
        cross_track_m = float(self.route_line_proj.distance(pt_proj))
        progress_m = float(self.route_line_proj.project(pt_proj))

        if is_new_fix:
            if cross_track_m > self.OFF_ROUTE_DIST_M:
                self.off_route_streak += 1
                if self.off_route_streak >= self.OFF_ROUTE_CONSECUTIVE:
                    self.off_route_streak = 0
                    self._plan_route(lat, lon, self.current_dest)
                    recalc_msg = "Recalculating."
                    self.last_nav_speak_time = now_ts
                    self.logger.log("recalculating", recalc_msg, loc=loc)
                    if self.pending_repeat_after_hazard:
                        self.pending_repeat_after_hazard = False
                    return [("recalculating", recalc_msg, True)]
            else:
                self.off_route_streak = 0

        # 6. Repeat pending instruction after a hazard interrupted navigation
        if self.pending_repeat_after_hazard and self.pending_instruction:
            msg = self.pending_instruction
            self.pending_repeat_after_hazard = False
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", msg, loc=loc)
            return [("instruction", msg, True)]

        # 7. Advance passed turns
        while self.next_turn_idx < len(self.turn_events):
            ev = self.turn_events[self.next_turn_idx]
            if progress_m > ev["dist_m"] + 3.0:
                self.next_turn_idx += 1
                self.last_straight_m = progress_m
            else:
                break

        remaining_road_m = max(0.0, self.total_road_m - progress_m)

        # 8. End of road / water caution zone & early water warning (< 40 m)
        end_trigger_m = self.water_caution_radius_m if is_water else self.arrival_radius_m
        if remaining_road_m <= end_trigger_m and not self.last_leg_spoken:
            if is_water:
                leg_msg = f"You are near {self.current_dest['spoken_name']}. Caution: water tank ahead. Stop here."
                self.last_leg_spoken = True
                self.last_instruction = leg_msg
                self.pending_instruction = leg_msg
                self.last_nav_speak_time = now_ts
                self.logger.log("arrival", leg_msg, loc=loc)
                self.stop()
                return [("arrival", leg_msg, True)]

            end_lat = self.route_details["network_end_lat"]
            end_lon = self.route_details["network_end_lon"]
            leg_m = self.ro.haversine(end_lat, end_lon, dest_lat, dest_lon)
            if leg_m < 0.5:
                leg_msg = f"{self.current_dest['spoken_name']} entrance is right in front of you."
            else:
                heading_ref = (
                    self.current_heading
                    if self.current_heading is not None
                    else self.route_details["segments"][-1]["exit_bearing"]
                )
                leg_brg = self.ro.bearing(end_lat, end_lon, dest_lat, dest_lon)
                rel_dir = self.ro.get_relative_direction(heading_ref, leg_brg)
                leg_steps = max(1, int(round(leg_m / self.step_length)))
                step_word = "step" if leg_steps == 1 else "steps"
                leg_msg = f"{self.current_dest['spoken_name']} entrance, {leg_steps} {step_word} {rel_dir}."

            self.last_leg_spoken = True
            self.last_instruction = leg_msg
            self.pending_instruction = leg_msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", leg_msg, loc=loc)
            return [("instruction", leg_msg, True)]

        if (
            is_water
            and not self.water_early_warn_spoken
            and remaining_road_m < self.WATER_EARLY_WARN_DIST_M
        ):
            self.water_early_warn_spoken = True
            warn_msg = self.WATER_EARLY_WARN_MSG
            self.last_instruction = warn_msg
            self.pending_instruction = warn_msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", warn_msg, loc=loc)
            return [("instruction", warn_msg, True)]

        # 9. Next upcoming turn node ("In 20 steps, ..." and "Turn ... now.")
        next_ev = self.turn_events[self.next_turn_idx] if self.next_turn_idx < len(self.turn_events) else None
        if next_ev is not None:
            dist_to_turn_m = next_ev["dist_m"] - progress_m
            steps_to_turn = dist_to_turn_m / self.step_length

            # Urgent execution cue ~6-8 m before turn (bypasses normal straight-interval timer)
            if -2.0 <= steps_to_turn <= self.now_turn_max_steps and not next_ev["warned_now"]:
                next_ev["warned_now"] = True
                next_ev["warned_20"] = True
                msg = f"{next_ev['action_cap']} now."
                self.last_instruction = msg
                self.pending_instruction = msg
                self.last_nav_speak_time = now_ts
                self.logger.log("instruction", msg, loc=loc)
                return [("instruction", msg, True)]

            # ~20-step advance cue
            if (
                self.PRE_TURN_MIN_STEPS < steps_to_turn <= self.PRE_TURN_MAX_STEPS
                and not next_ev["warned_20"]
                and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
            ):
                next_ev["warned_20"] = True
                display_steps = int(round(steps_to_turn))
                msg = f"In {display_steps} steps, {next_ev['action']}."
                self.last_instruction = msg
                self.pending_instruction = msg
                self.last_nav_speak_time = now_ts
                self.logger.log("instruction", msg, loc=loc)
                return [("instruction", msg, True)]

        # 10. Straight stretch periodic cue every 40 steps
        dist_since_straight = progress_m - self.last_straight_m
        next_turn_far = (next_ev is None) or ((next_ev["dist_m"] - progress_m) / self.step_length > self.PRE_TURN_MAX_STEPS)
        if (
            next_turn_far
            and dist_since_straight >= self.STRAIGHT_INTERVAL_STEPS * self.step_length
            and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
        ):
            self.last_straight_m = progress_m
            rem_total_m = remaining_road_m + float(self.route_details["last_leg_m"])
            rem_steps = max(1, int(round(rem_total_m / self.step_length)))
            step_word = "step" if rem_steps == 1 else "steps"
            msg = f"Continue straight. {rem_steps} {step_word} to {self.current_dest['spoken_name']}."
            self.last_instruction = msg
            self.pending_instruction = msg
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", msg, loc=loc)
            return [("instruction", msg, True)]

        # 11. Stationary timeout -> repeat current instruction once after 20 s
        if (
            is_new_fix
            and self.anchor_time is not None
            and (now_ts - self.anchor_time) >= self.STATIONARY_TIMEOUT_SEC
            and not self.stationary_repeated
            and self.last_instruction
            and (now_ts - self.last_nav_speak_time) >= self.MIN_NAV_SPEECH_INTERVAL_SEC
        ):
            self.stationary_repeated = True
            self.last_nav_speak_time = now_ts
            self.logger.log("instruction", self.last_instruction, loc=loc)
            return [("instruction", self.last_instruction, True)]

        return []
