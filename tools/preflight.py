"""
Siddaganga Mutt & College campus preflight check for Jarvis field tests.

Usage:
    python tools/preflight.py --campus siddaganga_mutt
"""

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import assistant
from camera_health import BLOCKED as CAM_BLOCKED, FROZEN as CAM_FROZEN, CameraHealthMonitor
from compass_heading import HeadingProvider, sensors_url_from_camera_url
from config_manager import get_camera_url, get_campus_files, get_microphone, load_config
from gps_receiver import GPS_FILENAME, get_current_location, is_port_accepting_local
from route_optimizer import RouteOptimizer
from tools.adb_gps_bridge import (
    check_phone_clock_skew,
    list_connected_devices,
    resolve_adb_path,
    select_target_device,
)
from turn_by_turn_core import signed_angle_diff_deg
from voice_engine import (
    VOSK_AVAILABLE,
    _is_valid_vosk_model_dir,
    build_nav_command_grammar,
    is_headset_device,
    select_input_device,
    vosk,
)


# A fix older than this means Traccar is replaying locations it saved while offline.
BACKLOG_AGE_S = 30.0


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    fix_hint: str = ""
    meta: dict = None


def _is_valid_number(val):
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def check_adb_and_reverse(
    adb_path=None,
    device=None,
    port=8081,
    resolve_adb_fn=resolve_adb_path,
    list_devices_fn=list_connected_devices,
    run_cmd_fn=subprocess.run,
    port_open_fn=is_port_accepting_local,
):
    """Verify an online ADB phone is attached, `adb reverse tcp:<port>` is active, and port is listening."""
    try:
        resolved_adb = resolve_adb_fn(adb_path)
    except Exception as exc:
        return CheckResult(
            name="ADB & Reverse",
            passed=False,
            detail=f"adb not found ({exc})",
            fix_hint="Install Android platform-tools or pass --adb-path <path-to-adb.exe>.",
            meta={},
        )

    try:
        online = list_devices_fn(resolved_adb)
    except Exception as exc:
        return CheckResult(
            name="ADB & Reverse",
            passed=False,
            detail=f"adb devices check failed ({exc})",
            fix_hint="Restart ADB server ('adb kill-server; adb start-server') and reconnect USB cable.",
            meta={"adb_path": resolved_adb},
        )

    serial = select_target_device(online, requested_serial=device)
    if not serial:
        msg = f"device '{device}' not online" if device else "no ADB device connected"
        return CheckResult(
            name="ADB & Reverse",
            passed=False,
            detail=msg,
            fix_hint="Plug in USB cable, enable USB debugging on phone, and accept the RSA prompt.",
            meta={"adb_path": resolved_adb, "online": online},
        )

    reverse_active = False
    reverse_detail = ""
    try:
        res = run_cmd_fn(
            [resolved_adb, "-s", serial, "reverse", "--list"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        spec = f"tcp:{int(port)}"
        if res.returncode == 0:
            for line in (res.stdout or "").splitlines():
                if spec in line:
                    reverse_active = True
                    reverse_detail = line.strip()
                    break
    except Exception as exc:
        reverse_detail = str(exc)

    local_open = bool(port_open_fn(int(port)))
    if not reverse_active:
        return CheckResult(
            name="ADB & Reverse",
            passed=False,
            detail=f"device={serial}, adb reverse tcp:{port} missing",
            fix_hint=f"Run 'python tools/adb_gps_bridge.py --port {port}' (or 'adb -s {serial} reverse tcp:{port} tcp:{port}').",
            meta={"adb_path": resolved_adb, "serial": serial},
        )
    if not local_open:
        return CheckResult(
            name="ADB & Reverse",
            passed=False,
            detail=f"device={serial}, reverse active ({reverse_detail}), but port {port} has no listener",
            fix_hint=f"Start 'python tools/adb_gps_bridge.py --port {port}' or Jarvis so gps_receiver listens on {port}.",
            meta={"adb_path": resolved_adb, "serial": serial},
        )

    return CheckResult(
        name="ADB & Reverse",
        passed=True,
        detail=f"device={serial}, reverse={reverse_detail}, port={port} listening",
        meta={"adb_path": resolved_adb, "serial": serial},
    )


def check_gps_live(
    gps_file=GPS_FILENAME,
    sample_window_s=4.5,
    max_interval_s=2.0,
    max_accuracy_m=25.0,
    max_skew_s=5.0,
    adb_path=None,
    device=None,
    poll_interval_s=0.25,
    read_loc_fn=get_current_location,
    skew_fn=check_phone_clock_skew,
    time_fn=time.time,
    mono_fn=time.monotonic,
    sleep_fn=time.sleep,
):
    """
    Check phone clock skew (< 5 s) and live GPS stream:
      - fixes arriving every <= 2 s
      - speed is a finite number (not None)
      - accuracy <= 25 m
    """
    skew_s = None
    skew_issue = None
    if adb_path:
        skew_s = skew_fn(adb_path, device, max_skew_sec=max_skew_s)
        if skew_s is None:
            skew_issue = "could not read phone clock over ADB"
        elif abs(float(skew_s)) >= float(max_skew_s):
            skew_issue = f"clock skew {skew_s:+.2f}s (>= {max_skew_s:.1f}s)"
    else:
        skew_issue = "ADB device missing so phone clock skew could not be verified"

    start_mono = mono_fn()
    deadline = start_mono + max(0.05, float(sample_window_s))
    seen_fixes = []  # list of (obs_mono, timestamp_key, fix_dict, age_s)
    seen_keys = set()
    latest_fix = None
    latest_age = None

    while True:
        loc = read_loc_fn(filename=gps_file, max_age=None)
        now_m = mono_fn()
        if loc is not None:
            fix = dict(loc.fix)
            latest_fix = fix
            latest_age = float(loc.age)
            ts_key = str(fix.get("timestamp") or fix.get("received_at") or f"{now_m:.3f}")
            if ts_key not in seen_keys:
                seen_keys.add(ts_key)
                seen_fixes.append((now_m, ts_key, fix, latest_age))

        # Early pass exit if clock ok, >=2 fresh distinct fixes arrived within max_interval_s, and latest fields pass
        if len(seen_fixes) >= 2 and latest_fix is not None:
            gaps = [seen_fixes[i][0] - seen_fixes[i - 1][0] for i in range(1, len(seen_fixes))]
            if (
                max(gaps) <= float(max_interval_s)
                and latest_age is not None
                and latest_age <= float(max_interval_s)
                and _is_valid_number(latest_fix.get("speed"))
                and _is_valid_number(latest_fix.get("accuracy"))
                and float(latest_fix.get("accuracy")) <= float(max_accuracy_m)
                and skew_issue is None
            ):
                break

        if now_m >= deadline:
            break
        sleep_fn(min(float(poll_interval_s), max(0.01, deadline - now_m)))

    issues = []
    hints = []
    if skew_issue:
        issues.append(skew_issue)
        hints.append("Enable 'Set time automatically' in phone Date & Time settings and connect ADB.")

    if latest_fix is None:
        issues.append(f"no fixes found in {gps_file}")
        hints.append("Open Traccar Client -> Status ON, URL http://127.0.0.1:8081, interval 1s, distance/angle 0, high accuracy.")
    else:
        if latest_age is not None and latest_age > BACKLOG_AGE_S:
            issues.append(
                f"phone is sending OLD saved locations (latest fix is {latest_age:.0f}s old) - "
                "Traccar is uploading its offline backlog"
            )
            hints.append(
                "Keep the bridge running and wait until the fix age drops below 2 s, or in Traccar "
                "Advanced settings turn OFF 'Offline buffering'. Always start the bridge before Traccar."
            )
        elif latest_age is None or latest_age > float(max_interval_s):
            issues.append(f"latest fix stale (age {latest_age:.1f}s > {max_interval_s:.1f}s)")
            hints.append("Keep Traccar Client active on screen or open Google Maps to wake GPS at 1 Hz.")
        elif len(seen_fixes) < 2:
            issues.append(f"only {len(seen_fixes)} fix in {sample_window_s:.1f}s (need <= {max_interval_s:.1f}s interval)")
            hints.append("Set Traccar Client frequency to 1 s with distance=0 and angle=0 filters, and keep GPS active.")
        else:
            gaps = [seen_fixes[i][0] - seen_fixes[i - 1][0] for i in range(1, len(seen_fixes))]
            if max(gaps) > float(max_interval_s):
                issues.append(f"fix gap {max(gaps):.1f}s (> {max_interval_s:.1f}s)")
                hints.append("Check Traccar frequency=1 s and disable battery optimization for Traccar.")

        spd = latest_fix.get("speed")
        if not _is_valid_number(spd):
            issues.append(f"speed is {spd!r} (must be a number)")
            hints.append("Ensure Traccar uses High Accuracy/GPS provider outdoors so speed is reported.")

        acc = latest_fix.get("accuracy")
        if not _is_valid_number(acc):
            issues.append(f"accuracy is {acc!r} (missing)")
            hints.append("Move under open sky until GPS reports accuracy <= 25 m.")
        elif float(acc) > float(max_accuracy_m):
            issues.append(f"accuracy {float(acc):.1f} m (> {max_accuracy_m:.1f} m)")
            hints.append("Move away from buildings / indoors toward open sky until accuracy <= 25 m.")

    if issues:
        # Deduplicate hints while preserving order
        uniq_hints = list(dict.fromkeys(hints))
        return CheckResult(
            name="Live GPS & Clock",
            passed=False,
            detail="; ".join(issues),
            fix_hint=" ".join(uniq_hints),
            meta={"fix": latest_fix, "skew_s": skew_s, "fixes_seen": len(seen_fixes)},
        )

    skew_txt = f"{skew_s:+.2f}s" if skew_s is not None else "n/a"
    return CheckResult(
        name="Live GPS & Clock",
        passed=True,
        detail=(
            f"fixes={len(seen_fixes)} (<={max_interval_s:.1f}s), "
            f"acc={float(latest_fix['accuracy']):.1f}m, "
            f"speed={float(latest_fix['speed']):.2f}m/s, "
            f"skew={skew_txt}"
        ),
        meta={"fix": latest_fix, "skew_s": skew_s, "fixes_seen": len(seen_fixes)},
    )


def check_geofence(campus_files, fix_dict=None, route_optimizer=None):
    """Check whether current GPS coordinates fall inside the active campus geofence."""
    display_name = campus_files.get("display_name", "Campus")
    if fix_dict is None or fix_dict.get("lat") is None or fix_dict.get("lon") is None:
        return CheckResult(
            name="Campus Geofence",
            passed=False,
            detail=f"no GPS coordinates to test {display_name} geofence",
            fix_hint="Fix Live GPS first so coordinates can be checked against the campus boundary.",
            meta={},
        )

    lat = float(fix_dict["lat"])
    lon = float(fix_dict["lon"])
    try:
        ro = route_optimizer or RouteOptimizer(
            osm_file=campus_files["osm_file"],
            graph_json_file=campus_files["graph_file"],
            campus_name=display_name,
        )
        dist_out = float(ro.distance_outside_campus_m(lat, lon))
    except Exception as exc:
        return CheckResult(
            name="Campus Geofence",
            passed=False,
            detail=f"could not load campus geofence ({exc})",
            fix_hint=f"Verify '{campus_files.get('osm_file')}' exists and is readable.",
            meta={},
        )

    if dist_out <= 0.0:
        edge_note = "" if ro.is_inside_start_geofence(lat, lon) else " (within 10m of edge)"
        return CheckResult(
            name="Campus Geofence",
            passed=True,
            detail=f"Inside {ro.campus_display_name} ({lat:.6f}, {lon:.6f}){edge_note}",
            meta={"distance_outside_m": 0.0},
        )

    dist_round = max(1, int(round(dist_out)))
    return CheckResult(
        name="Campus Geofence",
        passed=False,
        detail=f"{dist_round} m outside {ro.campus_display_name}",
        fix_hint=f"You are about {dist_round} m outside {ro.campus_display_name}. Move inside the campus boundary to navigate.",
        meta={"distance_outside_m": dist_out},
    )


def check_compass(
    camera_url,
    duration_s=3.0,
    poll_interval_s=0.35,
    min_delta_deg=1.0,
    provider=None,
    mono_fn=time.monotonic,
    sleep_fn=time.sleep,
):
    """Verify IP Webcam /sensors.json responds and compass heading changes while moved/rotated."""
    s_url = sensors_url_from_camera_url(camera_url)
    if not s_url:
        return CheckResult(
            name="Compass (/sensors.json)",
            passed=False,
            detail=f"camera_url '{camera_url}' is not an IP Webcam HTTP URL",
            fix_hint="Set 'camera_url' in config.json to 'http://<phone-ip>:8080/video'.",
            meta={},
        )

    hp = provider or HeadingProvider(camera_url=camera_url, http_timeout_s=0.8)
    headings = []
    sources = set()
    last_err = None

    start = mono_fn()
    deadline = start + max(0.05, float(duration_s))
    while True:
        try:
            hdg, _mag, src = hp.fetch_ipwebcam_once()
            if hdg is not None:
                headings.append(float(hdg) % 360.0)
                if src:
                    sources.add(src)
        except Exception as exc:
            last_err = exc

        if len(headings) >= 2:
            spread = max(abs(signed_angle_diff_deg(h, headings[0])) for h in headings)
            if spread >= float(min_delta_deg):
                return CheckResult(
                    name="Compass (/sensors.json)",
                    passed=True,
                    detail=f"{s_url} responding ({'/'.join(sorted(sources)) or 'sensor'}), heading changing (spread {spread:.1f} deg)",
                    meta={"spread_deg": spread, "samples": len(headings)},
                )

        now_m = mono_fn()
        if now_m >= deadline:
            break
        sleep_fn(min(float(poll_interval_s), max(0.01, deadline - now_m)))

    if not headings:
        return CheckResult(
            name="Compass (/sensors.json)",
            passed=False,
            detail=f"no sensor response from {s_url}" + (f" ({last_err})" if last_err else ""),
            fix_hint="In IP Webcam app enable 'Data logging -> Enable sensors' and check Wi-Fi/USB IP in camera_url.",
            meta={"samples": 0},
        )

    spread = max(abs(signed_angle_diff_deg(h, headings[0])) for h in headings)
    return CheckResult(
        name="Compass (/sensors.json)",
        passed=False,
        detail=f"{s_url} responded ({len(headings)} samples), heading stuck around {headings[0]:.1f} deg (spread {spread:.2f} < {min_delta_deg:.1f} deg)",
        fix_hint="Rotate the phone slightly during preflight (or wave in a figure-8 to calibrate the phone compass).",
        meta={"spread_deg": spread, "samples": len(headings)},
    )


def _sample_http_mjpeg_frames(camera_url, timeout_s=3.5, sample_sec=2.3, max_frames=12):
    """Read and decode JPEG frames from an HTTP MJPEG camera stream up to sample_sec."""
    import cv2
    import numpy as np

    req = urllib.request.Request(camera_url, method="GET")
    frames = []
    had_bytes = False
    buf = bytearray()
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        status = int(getattr(resp, "status", 200) or 200)
        start = time.monotonic()
        mon = CameraHealthMonitor(smooth_sec=0.0, frozen_sec=2.0)
        while len(frames) < max_frames:
            chunk = resp.read(8192)
            now_m = time.monotonic()
            if not chunk:
                break
            had_bytes = True
            buf.extend(chunk)
            while True:
                s_idx = buf.find(b"\xff\xd8")
                e_idx = buf.find(b"\xff\xd9", s_idx + 2) if s_idx >= 0 else -1
                if s_idx < 0 or e_idx < 0:
                    if len(buf) > 1_000_000:
                        del buf[:-65536]
                    break
                jpg_bytes = bytes(buf[s_idx : e_idx + 2])
                del buf[: e_idx + 2]
                arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    t_frame = time.monotonic()
                    frames.append((t_frame, decoded))
                    res = mon.update(frame=decoded, now=t_frame)
                    # Exit fast once we see 2+ changing non-blocked frames
                    if len(frames) >= 2 and mon._last_change_mono == t_frame and res["state"] != CAM_BLOCKED:
                        return status, had_bytes, frames
            if (now_m - start) >= float(sample_sec):
                break
    return status, had_bytes, frames


def _evaluate_startup_camera_frames(frames_with_mono, raw_label, http_status=None):
    """Assess decoded startup frames using CameraHealthMonitor; FAIL on BLOCKED or FROZEN."""
    status_prefix = f"HTTP {http_status}, " if http_status is not None else ""
    if not frames_with_mono:
        return CheckResult(
            name="Camera Stream",
            passed=False,
            detail=f"{raw_label} reachable ({status_prefix}no frames decoded / camera frozen)",
            fix_hint="Restart IP Webcam server or verify camera feed is actively streaming.",
            meta={"camera_url": raw_label, "state": CAM_FROZEN},
        )

    mon = CameraHealthMonitor(smooth_sec=0.0, frozen_sec=2.0)
    last_res = None
    for t_frame, fr in frames_with_mono:
        last_res = mon.update(frame=fr, now=float(t_frame))

    state = last_res["state"]
    metrics = last_res.get("metrics") or {}
    mean_luma = metrics.get("mean_luma")
    luma_txt = f", mean={mean_luma:.1f}/255" if mean_luma is not None else ""

    if state == CAM_BLOCKED:
        return CheckResult(
            name="Camera Stream",
            passed=False,
            detail=f"{raw_label} camera BLOCKED (covered/black{luma_txt})",
            fix_hint="Uncover the phone camera lens / lift phone off table or pocket before starting.",
            meta={"camera_url": raw_label, "state": state, "mean_luma": mean_luma},
        )
    if state == CAM_FROZEN:
        return CheckResult(
            name="Camera Stream",
            passed=False,
            detail=f"{raw_label} camera FROZEN (identical frames > 2 s)",
            fix_hint="Restart IP Webcam server on phone or wake the phone camera stream.",
            meta={"camera_url": raw_label, "state": state, "mean_luma": mean_luma},
        )

    return CheckResult(
        name="Camera Stream",
        passed=True,
        detail=f"{raw_label} reachable ({status_prefix}state={state}{luma_txt})",
        meta={"camera_url": raw_label, "state": state, "mean_luma": mean_luma},
    )


def check_camera_stream(camera_url, timeout_s=3.5, probe_fn=None, frames_probe_fn=None):
    """Verify configured camera_url stream is reachable AND neither BLOCKED nor FROZEN."""
    raw = str(camera_url or "").strip()
    if not raw:
        return CheckResult(
            name="Camera Stream",
            passed=False,
            detail="camera_url is empty",
            fix_hint="Set 'camera_url' in config.json (e.g. http://<phone-ip>:8080/video) or pass --camera.",
            meta={},
        )

    if frames_probe_fn is not None:
        status, frames = frames_probe_fn(raw, timeout_s)
        return _evaluate_startup_camera_frames(frames, raw, http_status=status)

    if probe_fn is not None:
        ok, detail = probe_fn(raw, timeout_s)
        return CheckResult(
            name="Camera Stream",
            passed=bool(ok),
            detail=detail,
            fix_hint="" if ok else "Start IP Webcam video server on phone and check camera_url.",
            meta={"camera_url": raw},
        )

    if raw.lower().startswith(("http://", "https://")):
        try:
            status, had_bytes, frames = _sample_http_mjpeg_frames(raw, timeout_s=timeout_s)
            if status >= 400 or not had_bytes:
                return CheckResult(
                    name="Camera Stream",
                    passed=False,
                    detail=f"{raw} returned HTTP {status} (no stream data)",
                    fix_hint="Start server in IP Webcam app and confirm the phone URL.",
                    meta={"camera_url": raw},
                )
            return _evaluate_startup_camera_frames(frames, raw, http_status=status)
        except Exception as exc:
            return CheckResult(
                name="Camera Stream",
                passed=False,
                detail=f"{raw} unreachable ({exc})",
                fix_hint="Open IP Webcam -> Start server, ensure phone and laptop share Wi-Fi/USB, and check camera_url.",
                meta={"camera_url": raw},
            )

    try:
        import cv2

        src = int(raw) if raw.lstrip("-").isdigit() else raw
        cap = cv2.VideoCapture(src)
        opened = bool(cap.isOpened())
        frames = []
        if opened:
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 2.2 and len(frames) < 6:
                ret, fr = cap.read()
                if ret and fr is not None:
                    frames.append((time.monotonic(), fr))
                time.sleep(0.05)
        cap.release()
        if opened:
            return _evaluate_startup_camera_frames(frames, f"local '{raw}'")
    except Exception as exc:
        return CheckResult(
            name="Camera Stream",
            passed=False,
            detail=f"camera '{raw}' failed ({exc})",
            fix_hint="Check camera index/URL or pass --camera http://<phone-ip>:8080/video.",
        )

    return CheckResult(
        name="Camera Stream",
        passed=False,
        detail=f"camera '{raw}' could not be opened",
        fix_hint="Check USB/webcam connection or IP Webcam URL.",
    )


def check_mic_and_vosk(
    microphone_pref="auto",
    vosk_model_dir="models/vosk/vosk-model-small-en-us-0.15",
    destinations_path="destinations.json",
    campus_name="Siddaganga Mutt",
    select_mic_fn=select_input_device,
    valid_vosk_fn=_is_valid_vosk_model_dir,
    load_vosk_fn=None,
):
    """Verify an audio input mic (headset preferred) opens and the Vosk model + grammar load cleanly."""
    sel = select_mic_fn(preferred=microphone_pref, verbose=False)
    chosen = sel[0] if isinstance(sel, tuple) else sel
    if chosen is None:
        return CheckResult(
            name="Microphone & Vosk",
            passed=False,
            detail="no working input microphone found",
            fix_hint="Plug in Bluetooth/USB headset mic, check Windows privacy/sound settings, or pass --mic <index>.",
            meta={},
        )

    mic_kind = "headset" if is_headset_device(chosen) else "built-in/non-headset"
    mic_desc = f"[{chosen['index']}] {chosen['name']} ({mic_kind})"

    if not valid_vosk_fn(vosk_model_dir):
        return CheckResult(
            name="Microphone & Vosk",
            passed=False,
            detail=f"mic={mic_desc}, invalid/missing Vosk model at '{vosk_model_dir}'",
            fix_hint=f"Download '{vosk_model_dir}' or start assistant once with internet so ensure_vosk_model downloads it.",
            meta={"mic": chosen},
        )

    grammar, _prompt = build_nav_command_grammar(destinations_path=destinations_path, campus_name=campus_name)
    try:
        if load_vosk_fn is not None:
            usable_count = int(load_vosk_fn(vosk_model_dir, grammar))
        else:
            if not VOSK_AVAILABLE or vosk is None:
                raise RuntimeError("vosk package is not installed")
            model = vosk.Model(vosk_model_dir)
            find_word = getattr(model, "vosk_model_find_word", None)
            usable = [
                str(p) for p in grammar
                if str(p) == "[unk]" or find_word is None or all(find_word(tok) >= 0 for tok in str(p).split())
            ]
            if "[unk]" not in usable:
                usable.append("[unk]")
            _rec = vosk.KaldiRecognizer(model, 16000.0, json.dumps(usable))
            usable_count = max(0, len(usable) - 1)
    except Exception as exc:
        return CheckResult(
            name="Microphone & Vosk",
            passed=False,
            detail=f"mic={mic_desc}, Vosk failed to load ({exc})",
            fix_hint="Verify 'vosk' is installed ('pip install vosk') and model files are uncorrupted.",
            meta={"mic": chosen},
        )

    note = "" if mic_kind == "headset" else " [no headset detected]"
    return CheckResult(
        name="Microphone & Vosk",
        passed=True,
        detail=f"mic={mic_desc}{note}, Vosk loaded ({usable_count} grammar phrases)",
        meta={"mic": chosen, "headset": mic_kind == "headset", "grammar_count": usable_count},
    )


def check_tts_cache(
    campus_files,
    config_data,
    cache_dir=assistant.TTS_CACHE_DIR,
    vocab_fn=assistant.build_alert_vocabulary,
    path_fn=assistant.get_tts_cache_path,
):
    """Verify every Edge-TTS phrase required for the active campus is present and non-empty in tts_cache."""
    vocab = vocab_fn(
        config_data=config_data,
        destinations_path=campus_files["destinations_file"],
        graph_path=campus_files["graph_file"],
        routes_dir=campus_files.get("routes_dir"),
    )
    missing = []
    for phrase in vocab:
        p = path_fn(phrase, cache_dir=cache_dir)
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            missing.append(phrase)

    campus_id = campus_files.get("key") or campus_files.get("campus_id", "siddaganga_mutt")
    if missing:
        sample = ", ".join(repr(x) for x in missing[:3])
        more = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
        return CheckResult(
            name="TTS Cache",
            passed=False,
            detail=f"missing {len(missing)}/{len(vocab)} cached phrases for {campus_id}: {sample}{more}",
            fix_hint=(
                "Regenerate TTS cache with: "
                f"python -c \"import assistant, config_manager; c=config_manager.load_config(); "
                f"cf=config_manager.get_campus_files('{campus_id}', config_data=c); "
                "assistant.pregenerate_tts_cache(assistant.build_alert_vocabulary(c, destinations_path=cf['destinations_file'], "
                "graph_path=cf['graph_file'], routes_dir=cf['routes_dir']))\" (needs internet once)"
            ),
            meta={"total": len(vocab), "missing": missing},
        )

    return CheckResult(
        name="TTS Cache",
        passed=True,
        detail=f"{len(vocab)}/{len(vocab)} phrases cached in '{cache_dir}' for {campus_id}",
        meta={"total": len(vocab), "missing": []},
    )


def run_preflight(args, runners=None):
    """Execute all 7 preflight checks and return (all_passed: bool, results: list[CheckResult])."""
    cfg = load_config()
    campus_files = get_campus_files(campus=args.campus, config_data=cfg)
    camera_url = args.camera if args.camera else get_camera_url(cfg)
    mic_pref = args.mic if args.mic else get_microphone(cfg)
    max_acc = float(args.max_accuracy if args.max_accuracy is not None else cfg.get("gps_max_accuracy_m", 25.0))
    vosk_dir = str(cfg.get("vosk_model_dir") or "models/vosk/vosk-model-small-en-us-0.15")

    r = runners or {}

    adb_res = r.get("adb", check_adb_and_reverse)(
        adb_path=args.adb_path,
        device=args.device,
        port=args.port,
    )
    adb_meta = adb_res.meta or {}
    gps_res = r.get("gps", check_gps_live)(
        gps_file=args.gps_file,
        sample_window_s=args.gps_window,
        max_interval_s=2.0,
        max_accuracy_m=max_acc,
        max_skew_s=5.0,
        adb_path=adb_meta.get("adb_path") if adb_res.passed else None,
        device=adb_meta.get("serial") if adb_res.passed else None,
    )
    fix_dict = (gps_res.meta or {}).get("fix")
    geo_res = r.get("geofence", check_geofence)(
        campus_files,
        fix_dict=fix_dict,
    )
    comp_res = r.get("compass", check_compass)(
        camera_url,
        duration_s=args.compass_window,
        min_delta_deg=args.compass_min_delta,
    )
    cam_res = r.get("camera", check_camera_stream)(camera_url)
    mic_res = r.get("mic_vosk", check_mic_and_vosk)(
        microphone_pref=mic_pref,
        vosk_model_dir=vosk_dir,
        destinations_path=campus_files["destinations_file"],
        campus_name=campus_files["display_name"],
    )
    tts_res = r.get("tts_cache", check_tts_cache)(
        campus_files,
        cfg,
        cache_dir=args.tts_dir,
    )

    results = [adb_res, gps_res, geo_res, comp_res, cam_res, mic_res, tts_res]
    return all(res.passed for res in results), results, campus_files


def format_preflight_report(all_passed, results, campus_files):
    """Format a human-readable PASS/FAIL report ending with READY or things to fix."""
    campus_id = campus_files.get("key") or campus_files.get("campus_id", "siddaganga_mutt")
    lines = [
        f"=== Jarvis Field Preflight ({campus_files['display_name']} [{campus_id}]) ==="
    ]
    for res in results:
        tag = "PASS" if res.passed else "FAIL"
        lines.append(f"[{tag}] {res.name}: {res.detail}")
        if not res.passed and res.fix_hint:
            lines.append(f"       Fix: {res.fix_hint}")

    lines.append("")
    if all_passed:
        lines.append("READY")
    else:
        lines.append("NOT READY - Things to fix:")
        for idx, res in enumerate((x for x in results if not x.passed), start=1):
            lines.append(f"  {idx}. {res.name}: {res.fix_hint or res.detail}")
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run hardware, GPS, compass, voice & cache preflight checks.")
    parser.add_argument("--campus", type=str, default=None, help="Campus key ('siddaganga_mutt' default or 'college')")
    parser.add_argument("--adb-path", type=str, default=None, help="Explicit path to adb.exe")
    parser.add_argument("--device", type=str, default=None, help="Target ADB device serial")
    parser.add_argument("--port", type=int, default=8081, help="GPS receiver / adb reverse port (default: 8081)")
    parser.add_argument("--camera", type=str, default=None, help="Override camera_url from config.json")
    parser.add_argument("--mic", type=str, default=None, help="Override microphone preference/index from config.json")
    parser.add_argument("--max-accuracy", type=float, default=25.0, help="Max acceptable GPS accuracy in meters (default: 25)")
    parser.add_argument("--gps-window", type=float, default=4.5, help="Seconds to observe live GPS fixes (default: 4.5)")
    parser.add_argument("--compass-window", type=float, default=3.0, help="Seconds to sample IP Webcam /sensors.json (default: 3.0)")
    parser.add_argument("--compass-min-delta", type=float, default=1.0, help="Min compass change in degrees during check (default: 1.0)")
    parser.add_argument("--gps-file", type=str, default=GPS_FILENAME, help="Path to latest_gps.json")
    parser.add_argument("--tts-dir", type=str, default=assistant.TTS_CACHE_DIR, help="Path to tts_cache directory")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    all_passed, results, campus_files = run_preflight(args)
    print(format_preflight_report(all_passed, results, campus_files))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
