"""
Phone compass heading provider for Jarvis chest-mounted navigation.

Priority order:
  1. IP Webcam /sensors.json (rot_vector or mag + accel or orientation)
  2. Termux:API over ADB (termux-sensor)
  3. GPS bearing fallback when speed > 0.7 m/s

Computes circular-smoothed heading in degrees [0, 360) clockwise from true/magnetic North
and detects unstable compass readings so Jarvis can suggest calibrating the compass.
"""

from collections import deque
import json
import math
import subprocess
import threading
import time
import urllib.parse
import urllib.request


COMPASS_STALE_SEC = 3.0
GPS_FALLBACK_MIN_SPEED_MPS = 0.7
GPS_HEADING_STALE_SEC = 4.0
SMOOTH_WINDOW_SAMPLES = 6
UNSTABLE_RESULTANT_THRESHOLD = 0.75
MIN_EARTH_MAG_UT = 15.0
MAX_EARTH_MAG_UT = 110.0


def sensors_url_from_camera_url(camera_url):
    """Derive http://<host>:<port>/sensors.json from an IP Webcam camera URL."""
    raw = str(camera_url or "").strip()
    if not raw or not raw.lower().startswith(("http://", "https://")):
        return None
    parts = urllib.parse.urlsplit(raw)
    if not parts.netloc:
        return None
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/sensors.json", "", ""))


def circular_mean_deg(angles_deg):
    """
    Compute (mean_deg, resultant_length_R) for angles in degrees.
    R in [0, 1] measures directional stability (1.0 = identical readings).
    """
    pts = [float(a) for a in (angles_deg or [])]
    if not pts:
        return None, 0.0
    sin_sum = sum(math.sin(math.radians(a)) for a in pts)
    cos_sum = sum(math.cos(math.radians(a)) for a in pts)
    n = float(len(pts))
    r_bar = math.hypot(sin_sum, cos_sum) / n
    if sin_sum == 0.0 and cos_sum == 0.0:
        return pts[-1] % 360.0, 0.0
    mean_deg = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0
    return mean_deg, r_bar


def rotation_matrix_from_rot_vector(vals):
    """
    Convert Android TYPE_ROTATION_VECTOR [qx, qy, qz (, qw)] into a 3x3 world-from-device
    rotation matrix R (rows map device axes into ENU world axes: East, North, Up).
    """
    if not vals or len(vals) < 3:
        return None
    qx, qy, qz = float(vals[0]), float(vals[1]), float(vals[2])
    if len(vals) >= 4 and vals[3] is not None:
        qw = float(vals[3])
    else:
        t = max(0.0, 1.0 - (qx * qx + qy * qy + qz * qz))
        qw = math.sqrt(t)
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        return None
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    return (
        (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)),
        (2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)),
        (2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)),
    )


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm_vec(v):
    mag = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if mag < 1e-6:
        return None, 0.0
    return (v[0] / mag, v[1] / mag, v[2] / mag), mag


def rotation_matrix_from_accel_mag(accel, mag):
    """
    Build world-from-device 3x3 rotation matrix R from Android accelerometer (m/s^2)
    and magnetometer (uT) vectors (equivalent to SensorManager.getRotationMatrix).
    """
    if not accel or not mag or len(accel) < 3 or len(mag) < 3:
        return None
    a_raw = (float(accel[0]), float(accel[1]), float(accel[2]))
    m_raw = (float(mag[0]), float(mag[1]), float(mag[2]))

    a_unit, a_len = _norm_vec(a_raw)
    if a_unit is None or a_len < 1.0:
        return None

    h_raw = _cross(m_raw, a_raw)
    h_unit, h_len = _norm_vec(h_raw)
    if h_unit is None or h_len < 1e-3:
        return None

    north_unit = _cross(a_unit, h_unit)
    return (h_unit, north_unit, a_unit)


def heading_from_rotation_matrix(R):
    """
    Compute compass heading [0, 360) for either:
      - upright/tilted chest mount (abs(R[2][2]) < 0.7): rear camera forward (-Z_dev)
      - nearly flat phone (abs(R[2][2]) >= 0.7): phone top edge (+Y_dev)
    """
    if R is None:
        return None
    if abs(R[2][2]) < 0.7:
        east = -R[0][2]
        north = -R[1][2]
    else:
        east = R[0][1]
        north = R[1][1]
    if abs(east) < 1e-6 and abs(north) < 1e-6:
        return None
    return math.degrees(math.atan2(east, north)) % 360.0


def _extract_ipwebcam_sample(sensor_entry):
    if not isinstance(sensor_entry, dict):
        return None
    data = sensor_entry.get("data")
    if isinstance(data, list) and data:
        last = data[-1]
        if isinstance(last, (list, tuple)) and len(last) >= 2 and isinstance(last[1], (list, tuple)):
            return [float(x) for x in last[1]]
        if isinstance(last, (list, tuple)) and all(isinstance(x, (int, float)) for x in last):
            return [float(x) for x in last]
    vals = sensor_entry.get("values")
    if isinstance(vals, (list, tuple)) and vals:
        return [float(x) for x in vals]
    return None


def _pick_sensor_values(payload, candidate_keys):
    if not isinstance(payload, dict):
        return None
    lower_map = {str(k).strip().lower(): v for k, v in payload.items()}
    for key in candidate_keys:
        if key in lower_map:
            sample = _extract_ipwebcam_sample(lower_map[key])
            if sample:
                return sample
    return None


def extract_ipwebcam_gravity(payload):
    """Extract latest 3-axis gravity or accelerometer vector [ax, ay, az] from IP Webcam /sensors.json."""
    vec = _pick_sensor_values(payload, ("gravity", "accel", "accelerometer"))
    if vec and len(vec) >= 3:
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    return None


def heading_from_ipwebcam_sensors(payload):
    """
    Parse IP Webcam /sensors.json payload.
    Returns (heading_deg_or_None, mag_norm_or_None, sensor_used_str_or_None).
    """
    mag = _pick_sensor_values(payload, ("mag", "magnetic_field", "magnetometer", "magnetic"))
    mag_norm = math.sqrt(sum(v * v for v in mag[:3])) if (mag and len(mag) >= 3) else None

    rot_vec = _pick_sensor_values(
        payload,
        ("rot_vector", "rotation_vector", "game_rot_vector", "game_rotation_vector"),
    )
    if rot_vec and len(rot_vec) >= 3:
        R = rotation_matrix_from_rot_vector(rot_vec)
        hdg = heading_from_rotation_matrix(R)
        if hdg is not None:
            return hdg, mag_norm, "rot_vector"

    accel = _pick_sensor_values(payload, ("accel", "accelerometer", "gravity"))
    if accel and mag:
        R = rotation_matrix_from_accel_mag(accel, mag)
        hdg = heading_from_rotation_matrix(R)
        if hdg is not None:
            return hdg, mag_norm, "mag+accel"

    orient = _pick_sensor_values(payload, ("orientation",))
    if orient and len(orient) >= 1:
        az = float(orient[0]) % 360.0
        return az, mag_norm, "orientation"

    return None, mag_norm, None


def heading_from_termux_sensor(payload):
    """
    Parse `termux-sensor -s "Rotation Vector,Magnetic Field,Accelerometer" -n 1` JSON output.
    Returns (heading_deg_or_None, mag_norm_or_None, sensor_used_str_or_None).
    """
    if not isinstance(payload, dict):
        return None, None, None

    def _get_vals(prefixes):
        for k, entry in payload.items():
            kl = str(k).strip().lower()
            if any(p in kl for p in prefixes) and isinstance(entry, dict):
                vals = entry.get("values")
                if isinstance(vals, (list, tuple)) and len(vals) >= 3:
                    return [float(x) for x in vals]
        return None

    mag = _get_vals(("magnetic", "magnetometer"))
    mag_norm = math.sqrt(sum(v * v for v in mag[:3])) if mag else None

    rot_vec = _get_vals(("rotation vector", "game rotation"))
    if rot_vec:
        hdg = heading_from_rotation_matrix(rotation_matrix_from_rot_vector(rot_vec))
        if hdg is not None:
            return hdg, mag_norm, "termux_rot_vector"

    accel = _get_vals(("accelerometer", "gravity"))
    if accel and mag:
        hdg = heading_from_rotation_matrix(rotation_matrix_from_accel_mag(accel, mag))
        if hdg is not None:
            return hdg, mag_norm, "termux_mag+accel"

    orient = _get_vals(("orientation",))
    if orient:
        return float(orient[0]) % 360.0, mag_norm, "termux_orientation"

    return None, mag_norm, None


class HeadingProvider:
    """
    Continuous circular-smoothed heading provider trying:
      1. IP Webcam /sensors.json
      2. Termux:API (`termux-sensor`) via ADB
      3. GPS bearing when speed > 0.7 m/s
    """

    def __init__(
        self,
        camera_url=None,
        adb_path="adb",
        adb_device=None,
        poll_interval_s=0.2,
        http_timeout_s=0.4,
        termux_timeout_s=1.2,
        window_size=SMOOTH_WINDOW_SAMPLES,
    ):
        self.sensors_url = sensors_url_from_camera_url(camera_url)
        self.adb_path = adb_path or "adb"
        self.adb_device = adb_device
        self.poll_interval_s = float(poll_interval_s)
        self.http_timeout_s = float(http_timeout_s)
        self.termux_timeout_s = float(termux_timeout_s)

        self._lock = threading.Lock()
        self._samples = deque(maxlen=max(3, int(window_size)))
        self._mag_norms = deque(maxlen=max(3, int(window_size)))
        self._last_source = "none"
        self._last_detail = ""
        self._last_sample_mono = -1e9
        self._gps_heading = None
        self._gps_speed = 0.0
        self._gps_mono = -1e9
        self._compass_unstable = False
        self._hint_spoken = False
        self._unavailable_spoken = False
        self._last_gravity = None
        self._last_gravity_mono = -1e9
        self._termux_disabled_until = 0.0
        self._running = False
        self._thread = None

    def fetch_ipwebcam_once(self):
        if not self.sensors_url:
            return None, None, None
        req = urllib.request.Request(self.sensors_url, method="GET")
        with urllib.request.urlopen(req, timeout=self.http_timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        payload = json.loads(raw)
        grav = extract_ipwebcam_gravity(payload)
        if grav is not None:
            with self._lock:
                self._last_gravity = grav
                self._last_gravity_mono = time.monotonic()
        return heading_from_ipwebcam_sensors(payload)

    def fetch_termux_once(self):
        if time.monotonic() < self._termux_disabled_until:
            return None, None, None
        base = [self.adb_path]
        if self.adb_device:
            base.extend(["-s", self.adb_device])
        sensor_arg = "Rotation Vector,Magnetic Field,Accelerometer"
        cmds = (
            base + ["shell", "termux-sensor", "-s", sensor_arg, "-n", "1"],
            base + ["shell", "/data/data/com.termux/files/usr/bin/termux-sensor", "-s", sensor_arg, "-n", "1"],
        )
        for cmd in cmds:
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.termux_timeout_s,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
            if proc.returncode != 0 or not proc.stdout.strip():
                continue
            try:
                payload = json.loads(proc.stdout)
                res = heading_from_termux_sensor(payload)
                if res[0] is not None:
                    return res
            except json.JSONDecodeError:
                continue
        # Avoid hammering ADB if termux-sensor is absent/unreachable
        self._termux_disabled_until = time.monotonic() + 15.0
        return None, None, None

    def _record_compass_sample(self, heading_deg, source, mag_norm=None, detail="", now_mono=None):
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._samples.append((now, float(heading_deg) % 360.0))
            if mag_norm is not None:
                self._mag_norms.append(float(mag_norm))
            self._last_source = source
            self._last_detail = detail or source
            self._last_sample_mono = now
            self._recompute_stability_locked(now)

    def _recompute_stability_locked(self, now):
        recent = [h for ts, h in self._samples if (now - ts) <= COMPASS_STALE_SEC]
        unstable = False
        if len(recent) >= 4:
            _mean, r_bar = circular_mean_deg(recent)
            if r_bar < UNSTABLE_RESULTANT_THRESHOLD:
                unstable = True
        if len(self._mag_norms) >= 3:
            avg_mag = sum(self._mag_norms) / len(self._mag_norms)
            if avg_mag < MIN_EARTH_MAG_UT or avg_mag > MAX_EARTH_MAG_UT:
                unstable = True
        self._compass_unstable = unstable

    def poll_once(self):
        """Poll IP Webcam first, then Termux:API fallback, returning True if a compass reading arrived."""
        try:
            hdg, mag_norm, detail = self.fetch_ipwebcam_once()
            if hdg is not None:
                self._record_compass_sample(hdg, "ip_webcam", mag_norm=mag_norm, detail=detail or "rot_vector")
                return True
        except Exception:
            pass

        try:
            hdg, mag_norm, detail = self.fetch_termux_once()
            if hdg is not None:
                self._record_compass_sample(hdg, "termux_sensor", mag_norm=mag_norm, detail=detail or "termux")
                return True
        except Exception:
            pass

        return False

    def probe_startup_source(self):
        """Probe available heading sources synchronously once at startup and return active source label."""
        try:
            hdg, mag_norm, detail = self.fetch_ipwebcam_once()
            if hdg is not None:
                self._record_compass_sample(hdg, "ip_webcam", mag_norm=mag_norm, detail=detail or "rot_vector")
                print(
                    f"[Heading] Active source: IP Webcam compass ({self.sensors_url}, sensor={detail}, "
                    f"heading={hdg:.0f} deg)."
                )
                return "ip_webcam"
        except Exception:
            pass

        self._termux_disabled_until = 0.0
        try:
            hdg, mag_norm, detail = self.fetch_termux_once()
            if hdg is not None:
                self._record_compass_sample(hdg, "termux_sensor", mag_norm=mag_norm, detail=detail or "termux")
                print(
                    f"[Heading] Active source: Termux:API termux-sensor ({detail}, heading={hdg:.0f} deg)."
                )
                return "termux_sensor"
        except Exception:
            pass

        print(
            "[Heading] Active source: GPS bearing fallback (speed > 0.7 m/s). "
            "Tip: enable 'Data logging -> Enable sensors' in IP Webcam for chest compass heading."
        )
        return "gps"

    def start(self):
        if self._running:
            return
        self._running = True

        def _loop():
            while self._running:
                self.poll_once()
                time.sleep(self.poll_interval_s)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        t = self._thread
        if t is not None and t.is_alive() and threading.current_thread() is not t:
            t.join(timeout=1.0)
        self._thread = None

    def update_gps_fix(self, fix_or_loc, now_mono=None):
        """Feed latest GPS fix for fallback bearing when speed > 0.7 m/s."""
        if fix_or_loc is None:
            return
        if hasattr(fix_or_loc, "fix"):
            fix = fix_or_loc.fix
        elif isinstance(fix_or_loc, (tuple, list)) and len(fix_or_loc) == 2 and isinstance(fix_or_loc[0], dict):
            fix = fix_or_loc[0]
        elif isinstance(fix_or_loc, dict):
            fix = fix_or_loc
        else:
            return
        if not isinstance(fix, dict):
            return
        spd = fix.get("speed")
        brg = fix.get("bearing")
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if spd is not None and float(spd) > GPS_FALLBACK_MIN_SPEED_MPS and brg is not None:
                self._gps_heading = float(brg) % 360.0
                self._gps_speed = float(spd)
                self._gps_mono = now
            else:
                # Speed below threshold (or missing speed/bearing): clear cached GPS heading so we never pan with a stale one.
                self._gps_heading = None
                self._gps_speed = float(spd) if spd is not None else 0.0
                self._gps_mono = -1e9

    def get_heading(self, gps_fix=None, now_mono=None):
        """
        Return dict:
          {
            "heading": float_deg_or_None,
            "source": "ip_webcam" | "termux_sensor" | "gps" | "none",
            "unstable": bool,
            "reliable": bool,
            "age_s": float_or_None,
          }
        """
        now = time.monotonic() if now_mono is None else float(now_mono)
        if gps_fix is not None:
            self.update_gps_fix(gps_fix, now_mono=now)

        with self._lock:
            recent = [h for ts, h in self._samples if (now - ts) <= COMPASS_STALE_SEC]
            if recent:
                smoothed, _r = circular_mean_deg(recent)
                age_s = max(0.0, now - self._last_sample_mono)
                return {
                    "heading": smoothed,
                    "source": self._last_source,
                    "unstable": bool(self._compass_unstable),
                    "reliable": True,
                    "age_s": age_s,
                }
            if self._gps_heading is not None and (now - self._gps_mono) <= GPS_HEADING_STALE_SEC:
                return {
                    "heading": self._gps_heading,
                    "source": "gps",
                    "unstable": False,
                    "reliable": True,
                    "age_s": max(0.0, now - self._gps_mono),
                }
            return {
                "heading": None,
                "source": "none",
                "unstable": False,
                "reliable": False,
                "age_s": None,
            }

    def consume_unstable_hint(self):
        """Return a one-time 'calibrate compass' voice hint if compass readings are unstable."""
        with self._lock:
            if self._compass_unstable and not self._hint_spoken:
                self._hint_spoken = True
                return "Compass readings are unstable. Calibrate compass."
            return None

    def consume_unavailable_hint(self, gps_fix=None, now_mono=None, heading_info=None):
        """Return 'Compass not available.' once when neither sensor compass nor >0.7 m/s GPS heading is available."""
        info = heading_info if heading_info is not None else self.get_heading(gps_fix=gps_fix, now_mono=now_mono)
        reliable = bool(info.get("reliable", info.get("heading") is not None))
        if not reliable:
            with self._lock:
                if not self._unavailable_spoken:
                    self._unavailable_spoken = True
                    return "Compass not available."
        return None

    def reset_unavailable_hint(self):
        """Allow the one-time 'Compass not available.' announcement to fire again on a new session."""
        with self._lock:
            self._unavailable_spoken = False

    def get_latest_gravity(self, max_age_s=3.0, now_mono=None):
        """Return latest (ax, ay, az) gravity/accel vector from /sensors.json if fresh within max_age_s, else None."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if self._last_gravity is not None and (now - self._last_gravity_mono) <= float(max_age_s):
                return self._last_gravity
            return None
