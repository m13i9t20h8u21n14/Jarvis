"""
Camera & mount health monitor for Jarvis obstacle detection safety.

Detects four failure/degraded conditions before YOLO/depth/stair/floor hazard alerts:
  - BLOCKED: very low brightness (mean < 25/255) AND very low structural detail
             (covers black lens covers, pockets, and sensor noise without real edges).
  - TOO_DARK: low brightness (mean < 55/255) with real edges/structure (night/dim scene).
  - FROZEN: stream delivers identical frames for > 2.0 s, or no new frame arrives for > 2.0 s.
  - LYING_FLAT: IP Webcam /sensors.json gravity/accelerometer vector stays predominantly on Z-axis
                (|az| / |a| >= 0.85) for > 2.0 s.

Degraded states are smoothed over ~1.0 s so single bad frames do not trigger false switches.
Normal alerts resume only after the camera has remained continuously healthy for 1.5 s.
"""

import hashlib
import math
import time

import cv2
import numpy as np


HEALTHY = "HEALTHY"
BLOCKED = "BLOCKED"
TOO_DARK = "TOO_DARK"
FROZEN = "FROZEN"
LYING_FLAT = "LYING_FLAT"

SUPPRESS_ALL_STATES = frozenset({BLOCKED, FROZEN, LYING_FLAT})
UNHEALTHY_STATES = frozenset({BLOCKED, TOO_DARK, FROZEN, LYING_FLAT})

STATE_MESSAGES = {
    BLOCKED: "Camera blocked.",
    TOO_DARK: "Too dark for the camera.",
    FROZEN: "Camera not updating.",
    LYING_FLAT: "Phone is lying flat.",
}
CLEAR_MESSAGE = "Camera clear."

DEFAULT_BLOCKED_MEAN_MAX = 25.0
DEFAULT_TOO_DARK_MEAN_MAX = 55.0
DEFAULT_LOW_DETAIL_LAP_VAR = 4.0
DEFAULT_LOW_DETAIL_EDGE_DENSITY = 0.005
DEFAULT_SMOOTH_SEC = 1.0
DEFAULT_FROZEN_SEC = 2.0
DEFAULT_FLAT_SEC = 2.0
DEFAULT_HEALTHY_RESUME_SEC = 1.5
DEFAULT_REMINDER_INTERVAL_SEC = 30.0
DEFAULT_FLAT_Z_RATIO = 0.85
DEFAULT_TOO_DARK_YOLO_CONF = 0.60


def compute_frame_metrics(frame):
    """
    Compute fast grayscale brightness & structural detail metrics for one BGR/gray frame.

    Uses a 5x5 Gaussian-smoothed Laplacian variance and Canny edge density on a small
    downscaled frame so pure camera sensor noise (high pixel-to-pixel variance without edges)
    is not mistaken for real visual detail.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return None

    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame

    h, w = gray.shape[:2]
    target_w = 160
    target_h = max(24, int(round(h * (target_w / max(1, w)))))
    small = cv2.resize(gray, (target_w, min(160, target_h)), interpolation=cv2.INTER_AREA)

    mean_luma = float(np.mean(small))
    blurred = cv2.GaussianBlur(small, (5, 5), 0)
    lap_var = float(cv2.Laplacian(blurred, cv2.CV_32F).var())
    edges = cv2.Canny(blurred, 20, 60)
    edge_density = float(np.count_nonzero(edges)) / float(edges.size)

    thumb = cv2.resize(small, (32, 24), interpolation=cv2.INTER_AREA)
    thumb_digest = hashlib.blake2b(thumb.tobytes(), digest_size=8).hexdigest()

    return {
        "mean_luma": mean_luma,
        "lap_var": lap_var,
        "edge_density": edge_density,
        "thumb": thumb,
        "thumb_digest": thumb_digest,
    }


def is_phone_lying_flat(gravity, flat_z_ratio=DEFAULT_FLAT_Z_RATIO):
    """Return True if 3-axis gravity/accelerometer vector indicates phone lies flat (|az|/|a| >= ratio)."""
    if gravity is None or len(gravity) < 3:
        return False
    ax, ay, az = float(gravity[0]), float(gravity[1]), float(gravity[2])
    mag = math.sqrt(ax * ax + ay * ay + az * az)
    if mag < 4.0:
        return False
    return (abs(az) / mag) >= float(flat_z_ratio)


def classify_frame_exposure(
    metrics,
    blocked_mean_max=DEFAULT_BLOCKED_MEAN_MAX,
    too_dark_mean_max=DEFAULT_TOO_DARK_MEAN_MAX,
    low_detail_lap_var=DEFAULT_LOW_DETAIL_LAP_VAR,
    low_detail_edge_density=DEFAULT_LOW_DETAIL_EDGE_DENSITY,
):
    """Classify single-frame exposure/detail metrics into BLOCKED, TOO_DARK, or HEALTHY."""
    if metrics is None:
        return BLOCKED

    mean_luma = metrics["mean_luma"]
    low_detail = (
        metrics["lap_var"] < float(low_detail_lap_var)
        and metrics["edge_density"] < float(low_detail_edge_density)
    )
    if mean_luma < float(blocked_mean_max) and low_detail:
        return BLOCKED
    if mean_luma < float(too_dark_mean_max):
        return TOO_DARK
    return HEALTHY


class CameraHealthMonitor:
    """
    Temporal state machine tracking camera/mount health across live frames and gravity samples.
    """

    def __init__(
        self,
        smooth_sec=DEFAULT_SMOOTH_SEC,
        frozen_sec=DEFAULT_FROZEN_SEC,
        flat_sec=DEFAULT_FLAT_SEC,
        healthy_resume_sec=DEFAULT_HEALTHY_RESUME_SEC,
        reminder_interval_sec=DEFAULT_REMINDER_INTERVAL_SEC,
        blocked_mean_max=DEFAULT_BLOCKED_MEAN_MAX,
        too_dark_mean_max=DEFAULT_TOO_DARK_MEAN_MAX,
        low_detail_lap_var=DEFAULT_LOW_DETAIL_LAP_VAR,
        low_detail_edge_density=DEFAULT_LOW_DETAIL_EDGE_DENSITY,
        flat_z_ratio=DEFAULT_FLAT_Z_RATIO,
        too_dark_yolo_conf=DEFAULT_TOO_DARK_YOLO_CONF,
    ):
        self.smooth_sec = float(smooth_sec)
        self.frozen_sec = float(frozen_sec)
        self.flat_sec = float(flat_sec)
        self.healthy_resume_sec = float(healthy_resume_sec)
        self.reminder_interval_sec = float(reminder_interval_sec)
        self.blocked_mean_max = float(blocked_mean_max)
        self.too_dark_mean_max = float(too_dark_mean_max)
        self.low_detail_lap_var = float(low_detail_lap_var)
        self.low_detail_edge_density = float(low_detail_edge_density)
        self.flat_z_ratio = float(flat_z_ratio)
        self.too_dark_yolo_conf = float(too_dark_yolo_conf)

        self.state = HEALTHY
        self.last_metrics = None
        self._last_frame_mono = None
        self._last_change_mono = None
        self._prev_thumb = None

        self._flat_since_mono = None
        self._pending_bad_state = None
        self._pending_bad_since = None
        self._healthy_since_mono = None
        self._last_spoken_time = -1e9
        self._has_ever_been_unhealthy = False

    def _raw_state(self, frame, gravity, now_mono):
        metrics = compute_frame_metrics(frame) if frame is not None else None
        if metrics is not None:
            self.last_metrics = metrics
            self._last_frame_mono = now_mono
            if self._prev_thumb is None:
                self._prev_thumb = metrics["thumb"]
                self._last_change_mono = now_mono
            else:
                mad = float(
                    np.mean(
                        np.abs(
                            metrics["thumb"].astype(np.int16)
                            - self._prev_thumb.astype(np.int16)
                        )
                    )
                )
                if mad > 0.5:
                    self._prev_thumb = metrics["thumb"]
                    self._last_change_mono = now_mono
        elif self._last_frame_mono is None:
            self._last_frame_mono = now_mono
            self._last_change_mono = now_mono

        # 1. Stream stopped delivering frames (> 2 s) -> FROZEN
        no_frame_elapsed = now_mono - (self._last_frame_mono if self._last_frame_mono is not None else now_mono)
        same_frame_elapsed = now_mono - (self._last_change_mono if self._last_change_mono is not None else now_mono)
        if frame is None and no_frame_elapsed > self.frozen_sec:
            return FROZEN, metrics

        # 2. Check lying flat (> 2 s)
        if is_phone_lying_flat(gravity, flat_z_ratio=self.flat_z_ratio):
            if self._flat_since_mono is None:
                self._flat_since_mono = now_mono
            if (now_mono - self._flat_since_mono) > self.flat_sec:
                return LYING_FLAT, metrics
        else:
            self._flat_since_mono = None

        # 3. Check exposure/detail & identical-frame freeze
        if metrics is not None:
            exp_state = classify_frame_exposure(
                metrics,
                blocked_mean_max=self.blocked_mean_max,
                too_dark_mean_max=self.too_dark_mean_max,
                low_detail_lap_var=self.low_detail_lap_var,
                low_detail_edge_density=self.low_detail_edge_density,
            )
            # Covered lenses emit identical black frames; keep those classified as BLOCKED rather than FROZEN.
            if exp_state == BLOCKED:
                return BLOCKED, metrics
            if same_frame_elapsed > self.frozen_sec:
                return FROZEN, metrics
            return exp_state, metrics

        # Transient missed frame under 2 s -> keep neutral/healthy until frozen_sec elapses
        return HEALTHY, None

    def update(self, frame=None, gravity=None, now=None):
        """
        Update monitor with one camera frame (or None if read failed) and optional gravity (ax, ay, az).

        Returns dict:
          {
            "state": "HEALTHY" | "BLOCKED" | "TOO_DARK" | "FROZEN" | "LYING_FLAT",
            "raw_state": str,
            "suppress_all_hazards": bool,
            "suppress_path_clear": bool,
            "too_dark_mode": bool,
            "min_yolo_conf": float | None,
            "require_yolo_for_wall": bool,
            "speak_msg": str | None,
            "double_haptic": bool,
            "metrics": dict | None,
          }
        """
        now_mono = time.monotonic() if now is None else float(now)
        raw_state, metrics = self._raw_state(frame, gravity, now_mono)

        speak_msg = None
        double_haptic = False

        if raw_state in UNHEALTHY_STATES:
            self._healthy_since_mono = None
            # FROZEN / LYING_FLAT already require >2s accumulation before raw_state flips, so activate immediately;
            # BLOCKED / TOO_DARK smooth over ~1.0s so a single dark frame doesn't trigger.
            needed_smooth = 0.0 if raw_state in (FROZEN, LYING_FLAT) else self.smooth_sec
            if self._pending_bad_state != raw_state:
                self._pending_bad_state = raw_state
                self._pending_bad_since = now_mono

            elapsed_bad = now_mono - self._pending_bad_since
            if elapsed_bad >= needed_smooth:
                if self.state != raw_state:
                    self.state = raw_state
                    self._has_ever_been_unhealthy = True
                    speak_msg = STATE_MESSAGES[raw_state]
                    self._last_spoken_time = now_mono
                    double_haptic = True
                elif (now_mono - self._last_spoken_time) >= self.reminder_interval_sec:
                    speak_msg = STATE_MESSAGES[raw_state]
                    self._last_spoken_time = now_mono
        else:
            self._pending_bad_state = None
            self._pending_bad_since = None
            if self.state in UNHEALTHY_STATES:
                if self._healthy_since_mono is None:
                    self._healthy_since_mono = now_mono
                if (now_mono - self._healthy_since_mono) >= self.healthy_resume_sec:
                    self.state = HEALTHY
                    self._healthy_since_mono = None
                    if self._has_ever_been_unhealthy:
                        speak_msg = CLEAR_MESSAGE
                    self._last_spoken_time = now_mono
                elif (now_mono - self._last_spoken_time) >= self.reminder_interval_sec:
                    speak_msg = STATE_MESSAGES[self.state]
                    self._last_spoken_time = now_mono

        suppress_all = self.state in SUPPRESS_ALL_STATES
        too_dark_mode = self.state == TOO_DARK
        return {
            "state": self.state,
            "raw_state": raw_state,
            "suppress_all_hazards": suppress_all,
            "suppress_path_clear": self.state in UNHEALTHY_STATES,
            "too_dark_mode": too_dark_mode,
            "min_yolo_conf": self.too_dark_yolo_conf if too_dark_mode else None,
            "require_yolo_for_wall": too_dark_mode,
            "speak_msg": speak_msg,
            "double_haptic": double_haptic,
            "metrics": metrics or self.last_metrics,
        }


def draw_camera_health_hud(
    frame,
    cam_state,
    hud_text="",
    hud_color=(0, 255, 0),
    ts_str="",
):
    """Draw bottom status banner, wall-clock timestamp, and camera health badge on a BGR HUD frame."""
    if frame is None:
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    else:
        canvas = frame
    height, width = canvas.shape[:2]

    state_label = f"CAM: {str(cam_state or HEALTHY).replace('_', ' ')}"
    if cam_state in (BLOCKED, FROZEN):
        badge_color = (0, 0, 255)
    elif cam_state in (TOO_DARK, LYING_FLAT):
        badge_color = (0, 180, 255)
    else:
        badge_color = (0, 220, 0)

    cv2.rectangle(canvas, (max(8, width - 255), 8), (width - 8, 44), (0, 0, 0), -1)
    cv2.putText(
        canvas,
        state_label,
        (max(14, width - 248), 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        badge_color,
        2,
    )

    if ts_str:
        cv2.rectangle(canvas, (8, 8), (245, 44), (0, 0, 0), -1)
        cv2.putText(canvas, ts_str, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    if hud_text:
        cv2.rectangle(
            canvas,
            (8, height - 38),
            (min(width - 8, 18 + len(hud_text) * 11), height - 8),
            (0, 0, 0),
            -1,
        )
        cv2.putText(canvas, hud_text, (14, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hud_color, 2)

    return canvas
