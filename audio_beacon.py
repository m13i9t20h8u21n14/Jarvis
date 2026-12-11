"""
Stereo spatial audio beacon inspired by Microsoft Soundscape for blind pedestrian navigation.

Generates a soft repeating stereo tick panned left/right according to the relative
bearing from the user's compass heading to the next route waypoint:
  - Straight ahead (|delta| <= 10 deg): centered, equal L/R gain, bright tick.
  - Left / Right: stereo-panned proportionally toward left or right ear.
  - Behind (|delta| > 105 deg): darker low-pitched rear tick so front vs behind is distinct.
  - Within 20 m of an upcoming turn: faster tick cadence.
  - Stops cleanly when navigation stops/arrives or when toggled off ("beacon off").
  - Pauses completely during hazard speech/alerts and lowers volume during normal speech.
"""

import math
import threading
import time
import numpy as np

from turn_by_turn_core import bearing_deg, signed_angle_diff_deg

try:
    import pygame
except ImportError:
    pygame = None


CENTER_DEADBAND_DEG = 10.0
BEHIND_THRESHOLD_DEG = 105.0
FAST_CADENCE_DIST_M = 20.0
NORMAL_INTERVAL_SEC = 0.85
FAST_MIN_INTERVAL_SEC = 0.25
FAST_MAX_INTERVAL_SEC = 0.45

DEFAULT_BEACON_VOLUME = 0.35
DUCKED_BEACON_VOLUME = 0.10


def compute_beacon_pan(user_heading_deg, waypoint_bearing_deg):
    """
    Compute stereo panning gains and spatial region for user_heading_deg -> waypoint_bearing_deg.

    Returns dict:
      - delta_deg: signed shortest angle in (-180, 180] (positive = clockwise / right)
      - pan: normalized lateral pan in [-1.0 (left), +1.0 (right)]
      - left_gain: float in [0.0, 1.0]
      - right_gain: float in [0.0, 1.0]
      - behind: bool (True when |delta_deg| > 105 deg)
      - region: 'center' | 'left' | 'right' | 'behind'
    """
    delta = signed_angle_diff_deg(float(waypoint_bearing_deg), float(user_heading_deg))
    abs_d = abs(delta)
    is_behind = abs_d > BEHIND_THRESHOLD_DEG

    if abs_d <= CENTER_DEADBAND_DEG:
        return {
            "delta_deg": delta,
            "pan": 0.0,
            "left_gain": 0.7071,
            "right_gain": 0.7071,
            "behind": False,
            "region": "center",
        }

    # Map lateral offset smoothly to [-1, +1] peaking around +-90 deg.
    # For rear hemisphere (>90 deg), fold sin(delta) so 180 deg settles near pan=0.0 while keeping slight L/R bias.
    raw_pan = math.sin(math.radians(delta))
    # Preserve strong ear separation around 30..150 deg by clamping magnitude smoothly
    if abs_d <= 90.0:
        pan = math.copysign(min(1.0, abs_d / 75.0), delta)
    else:
        # From 90 -> 180 deg, transition from full side (+/-1.0) back toward centered rear (0.0)
        pan = raw_pan

    theta = (pan + 1.0) * (math.pi / 4.0)  # 0 (left) .. pi/2 (right)
    left_gain = float(math.cos(theta))
    right_gain = float(math.sin(theta))

    if is_behind:
        region = "behind"
    elif pan < 0.0:
        region = "left"
    else:
        region = "right"

    return {
        "delta_deg": delta,
        "pan": float(pan),
        "left_gain": left_gain,
        "right_gain": right_gain,
        "behind": is_behind,
        "region": region,
    }


def compute_beacon_tick_interval(dist_to_turn_m, active=True):
    """
    Return tick interval in seconds:
      - Normal walking (> 20 m to turn or None): 0.85 s
      - Within 20 m of a turn: speeds up from 0.45 s at 20 m down to 0.25 s at 0 m.
    """
    if not active:
        return None
    if dist_to_turn_m is None:
        return NORMAL_INTERVAL_SEC
    d = float(dist_to_turn_m)
    if d > FAST_CADENCE_DIST_M:
        return NORMAL_INTERVAL_SEC
    frac = max(0.0, min(1.0, d / FAST_CADENCE_DIST_M))
    return round(FAST_MIN_INTERVAL_SEC + (FAST_MAX_INTERVAL_SEC - FAST_MIN_INTERVAL_SEC) * frac, 4)


def synthesize_stereo_tick_pcm(left_gain, right_gain, behind=False, sample_rate=22050, duration_s=0.045):
    """
    Generate an int16 stereo PCM array (N, 2) for a soft click/tick with zero click artifacts.
    Forward ticks use a crisp 880 Hz soft woodblock/marimba ping; rear ticks use a muted 390 Hz ping.
    """
    n_samples = max(64, int(round(sample_rate * duration_s)))
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False)
    freq = 390.0 if behind else 880.0
    harmonic = 0.0 if behind else 0.25 * np.sin(2.0 * np.pi * (freq * 1.5) * t)
    attack = np.minimum(1.0, t / 0.004)
    decay = np.exp(-t / (0.016 if behind else 0.012))
    env = attack * decay
    mono = (np.sin(2.0 * np.pi * freq * t) + harmonic) * env

    gain_scale = 0.28 * (0.72 if behind else 1.0)
    left = np.clip(mono * float(left_gain) * gain_scale, -1.0, 1.0)
    right = np.clip(mono * float(right_gain) * gain_scale, -1.0, 1.0)
    stereo = np.column_stack((left, right))
    return (stereo * 32767.0).astype(np.int16)


class AudioBeacon:
    """
    Background stereo audio beacon controller synced with live navigation state.
    Plays on a dedicated pygame.mixer.Channel so TTS music playback is never blocked.
    """

    def __init__(self, sample_rate=22050, channel_id=1):
        self.sample_rate = int(sample_rate)
        self.channel_id = int(channel_id)
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

        self._active = False
        self._enabled = True
        self._user_heading = None
        self._heading_reliable = False
        self._waypoint_bearing = None
        self._dist_to_turn_m = None
        self._hazard_active = False
        self._speaking = False
        self._last_tick_mono = 0.0
        self.tick_count = 0

    def _ensure_mixer(self):
        if pygame is None:
            return None
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=self.sample_rate, size=-16, channels=2, buffer=512)
            if pygame.mixer.get_num_channels() <= self.channel_id:
                pygame.mixer.set_num_channels(self.channel_id + 1)
            return pygame.mixer.Channel(self.channel_id)
        except Exception:
            return None

    def update_state(
        self,
        active=False,
        enabled=True,
        user_heading=None,
        user_lat=None,
        user_lon=None,
        waypoint_lat=None,
        waypoint_lon=None,
        waypoint_bearing=None,
        dist_to_turn_m=None,
        hazard_active=False,
        speaking=False,
        heading_reliable=None,
    ):
        """Update live beacon state from the navigation loop."""
        wp_brg = waypoint_bearing
        if wp_brg is None and None not in (user_lat, user_lon, waypoint_lat, waypoint_lon):
            wp_brg = bearing_deg(float(user_lat), float(user_lon), float(waypoint_lat), float(waypoint_lon))

        reliable = (user_heading is not None) if heading_reliable is None else (bool(heading_reliable) and (user_heading is not None))
        with self._lock:
            self._active = bool(active)
            self._enabled = bool(enabled)
            self._heading_reliable = bool(reliable)
            self._user_heading = (float(user_heading) % 360.0) if (reliable and user_heading is not None) else None
            self._waypoint_bearing = float(wp_brg) % 360.0 if wp_brg is not None else None
            self._dist_to_turn_m = float(dist_to_turn_m) if dist_to_turn_m is not None else None
            self._hazard_active = bool(hazard_active)
            self._speaking = bool(speaking)

    def _play_tick(self, pan_info, volume):
        ch = self._ensure_mixer()
        if ch is None:
            return False
        pcm = synthesize_stereo_tick_pcm(
            pan_info["left_gain"],
            pan_info["right_gain"],
            behind=pan_info["behind"],
            sample_rate=self.sample_rate,
        )
        try:
            snd = pygame.sndarray.make_sound(pcm)
            ch.set_volume(max(0.0, min(1.0, float(volume))))
            ch.play(snd)
            return True
        except Exception:
            return False

    def step(self, now_mono=None, play_audio=True):
        """
        Evaluate whether a beacon tick should emit right now.
        Returns None if silent/skipped, else dict with pan & interval details.
        """
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if not (self._active and self._enabled):
                return None
            if self._hazard_active:
                return None
            if self._heading_reliable and self._user_heading is not None and self._waypoint_bearing is None:
                return None
            interval = compute_beacon_tick_interval(self._dist_to_turn_m, active=True)
            if interval is None or (now - self._last_tick_mono) < interval:
                return None

            if not self._heading_reliable or self._user_heading is None:
                pan_info = {
                    "delta_deg": 0.0,
                    "pan": 0.0,
                    "left_gain": 0.7071,
                    "right_gain": 0.7071,
                    "behind": False,
                    "region": "center",
                    "heading_reliable": False,
                }
            else:
                pan_info = compute_beacon_pan(self._user_heading, self._waypoint_bearing)
                pan_info["heading_reliable"] = True
            volume = DUCKED_BEACON_VOLUME if self._speaking else DEFAULT_BEACON_VOLUME
            self._last_tick_mono = now
            self.tick_count += 1

        if play_audio:
            self._play_tick(pan_info, volume)
        return {
            **pan_info,
            "interval_sec": interval,
            "volume": volume,
        }

    def start(self):
        """Start daemon beacon thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _run_loop(self):
        while self._running:
            self.step(play_audio=True)
            time.sleep(0.04)

    def stop(self):
        """Stop background beacon thread cleanly."""
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
        if pygame is not None and pygame.mixer.get_init():
            try:
                pygame.mixer.Channel(self.channel_id).stop()
            except Exception:
                pass
