import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

import assistant
from camera_health import (
    BLOCKED,
    CLEAR_MESSAGE,
    FROZEN,
    HEALTHY,
    LYING_FLAT,
    STATE_MESSAGES,
    TOO_DARK,
    CameraHealthMonitor,
    classify_frame_exposure,
    compute_frame_metrics,
    draw_camera_health_hud,
    is_phone_lying_flat,
)
from compass_heading import HeadingProvider, extract_ipwebcam_gravity
import config_manager


def _make_pure_black_frame(h=240, w=320):
    return np.zeros((h, w, 3), dtype=np.uint8)


def _make_noisy_dark_frame(h=240, w=320, mean=10, sigma=2.5, seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.normal(loc=mean, scale=sigma, size=(h, w, 3))
    return np.clip(arr, 0, 255).astype(np.uint8)


def _make_dark_structured_frame(h=240, w=320):
    """Dark night scene (low brightness < 55) that clearly has real door/obstacle edges."""
    img = np.full((h, w, 3), 18, dtype=np.uint8)
    cv2.rectangle(img, (60, 30), (160, 220), (52, 52, 52), -1)
    cv2.rectangle(img, (200, 70), (290, 200), (46, 46, 46), 3)
    cv2.line(img, (0, 190), (w, 190), (48, 48, 48), 3)
    return img


def _make_normal_frame(h=240, w=320, shift_x=0):
    """Well-lit textured scene with shapes."""
    img = np.full((h, w, 3), 135, dtype=np.uint8)
    x1 = max(0, min(w - 60, 80 + shift_x))
    cv2.rectangle(img, (x1, 40), (x1 + 60, 190), (40, 170, 210), -1)
    cv2.circle(img, (230, 110), 42, (220, 60, 60), -1)
    cv2.line(img, (0, 200), (w, 200), (30, 30, 30), 4)
    return img


def test_frame_metrics_classification_pure_black_noise_dark_normal():
    black_m = compute_frame_metrics(_make_pure_black_frame())
    assert classify_frame_exposure(black_m) == BLOCKED

    noise_m = compute_frame_metrics(_make_noisy_dark_frame(mean=10, sigma=3.0))
    assert noise_m["mean_luma"] < 25.0
    assert classify_frame_exposure(noise_m) == BLOCKED

    dark_m = compute_frame_metrics(_make_dark_structured_frame())
    assert dark_m["mean_luma"] < 55.0
    assert classify_frame_exposure(dark_m) == TOO_DARK

    normal_m = compute_frame_metrics(_make_normal_frame())
    assert normal_m["mean_luma"] >= 55.0
    assert classify_frame_exposure(normal_m) == HEALTHY


def test_smoothing_no_hazard_suppression_reminder_and_recovery():
    mon = CameraHealthMonitor(smooth_sec=1.0, frozen_sec=2.0, flat_sec=2.0, healthy_resume_sec=1.5, reminder_interval_sec=30.0)
    stab = assistant.ObstacleStabilizer(streak_required=1, repeat_cooldown=10.0, clear_delay_s=3.0)

    # Normal frame -> confirm hazard fires initially
    normal0 = _make_normal_frame(shift_x=0)
    normal1 = _make_normal_frame(shift_x=12)
    assert mon.update(normal0, now=0.0)["state"] == HEALTHY
    r_haz = stab.evaluate_alert(True, obs_type="Wall", steps=2, location="ahead", command="Stop", risk_score=85.0, now=0.5)
    assert r_haz["action"] == "hazard"

    # A single black frame (< 1.0 s) does NOT flip state to BLOCKED
    single_blk = mon.update(_make_pure_black_frame(), now=1.0)
    assert single_blk["state"] == HEALTHY and single_blk["speak_msg"] is None
    assert mon.update(normal1, now=1.2)["state"] == HEALTHY

    # Continuous black + sensor noise for >= 1.0 s -> BLOCKED + double haptic + once-spoken message
    b0 = mon.update(_make_noisy_dark_frame(seed=1), now=10.0)
    assert b0["state"] == HEALTHY
    b1 = mon.update(_make_noisy_dark_frame(seed=2), now=10.6)
    assert b1["state"] == HEALTHY
    b2 = mon.update(_make_noisy_dark_frame(seed=3), now=11.1)
    assert b2["state"] == BLOCKED
    assert b2["suppress_all_hazards"] is True
    assert b2["suppress_path_clear"] is True
    assert b2["double_haptic"] is True
    assert b2["speak_msg"] == STATE_MESSAGES[BLOCKED] == "Camera blocked."

    # While BLOCKED: obstacle stabilizer reset -> zero hazards and zero "Path is clear."
    if b2["suppress_all_hazards"]:
        stab.reset()
    r_suppressed = stab.evaluate_alert(False, now=15.0, suppress_clear=b2["suppress_path_clear"])
    assert r_suppressed["action"] == "none"

    # Subsequent BLOCKED updates before 30 s must NOT repeat speech or double haptic
    b3 = mon.update(_make_pure_black_frame(), now=25.0)
    assert b3["state"] == BLOCKED and b3["speak_msg"] is None and b3["double_haptic"] is False

    # Reminder fires at >= 30 s
    b4 = mon.update(_make_pure_black_frame(), now=41.5)
    assert b4["state"] == BLOCKED and b4["speak_msg"] == STATE_MESSAGES[BLOCKED] and b4["double_haptic"] is False

    # Normal frames must stay continuous for 1.5 s before resuming HEALTHY and saying "Camera clear." once
    r0 = mon.update(_make_normal_frame(shift_x=4), now=50.0)
    assert r0["state"] == BLOCKED and r0["suppress_all_hazards"] is True
    r1 = mon.update(_make_normal_frame(shift_x=16), now=51.0)
    assert r1["state"] == BLOCKED and r1["speak_msg"] is None
    r2 = mon.update(_make_normal_frame(shift_x=28), now=51.6)
    assert r2["state"] == HEALTHY and r2["suppress_all_hazards"] is False and r2["speak_msg"] == CLEAR_MESSAGE == "Camera clear."
    r3 = mon.update(_make_normal_frame(shift_x=40), now=52.0)
    assert r3["state"] == HEALTHY and r3["speak_msg"] is None


def test_frozen_identical_and_missing_frames_and_lying_flat():
    mon = CameraHealthMonitor(smooth_sec=1.0, frozen_sec=2.0, flat_sec=2.0, healthy_resume_sec=1.5)
    frozen_frame = _make_normal_frame(shift_x=5)

    # Identical normal frames <= 2 s stay HEALTHY; > 2 s -> FROZEN
    assert mon.update(frozen_frame, now=0.0)["state"] == HEALTHY
    assert mon.update(frozen_frame.copy(), now=1.5)["state"] == HEALTHY
    f_res = mon.update(frozen_frame.copy(), now=2.2)
    assert f_res["state"] == FROZEN
    assert f_res["suppress_all_hazards"] is True
    assert f_res["double_haptic"] is True
    assert f_res["speak_msg"] == "Camera not updating."

    # Recover cleanly after changing frames for 1.5 s
    assert mon.update(_make_normal_frame(shift_x=25), now=3.0)["state"] == FROZEN
    assert mon.update(_make_normal_frame(shift_x=35), now=4.6)["state"] == HEALTHY

    # Missing frames (frame=None) for > 2.0 s -> FROZEN
    mon_drop = CameraHealthMonitor(frozen_sec=2.0)
    assert mon_drop.update(_make_normal_frame(shift_x=0), now=0.0)["state"] == HEALTHY
    assert mon_drop.update(None, now=1.5)["state"] == HEALTHY
    drop_res = mon_drop.update(None, now=2.3)
    assert drop_res["state"] == FROZEN and drop_res["suppress_all_hazards"] is True

    # Lying flat: gravity on Z axis (0, 0, 9.8) > 2.0 s -> LYING_FLAT ("Phone is lying flat.")
    mon_flat = CameraHealthMonitor(flat_sec=2.0)
    assert is_phone_lying_flat((0.2, 0.3, 9.75)) is True
    assert is_phone_lying_flat((0.1, 9.6, 1.5)) is False  # Upright chest mount

    assert mon_flat.update(_make_normal_frame(shift_x=0), gravity=(0.1, 0.2, 9.8), now=10.0)["state"] == HEALTHY
    assert mon_flat.update(_make_normal_frame(shift_x=10), gravity=(0.1, 0.2, -9.7), now=11.5)["state"] == HEALTHY
    flat_res = mon_flat.update(_make_normal_frame(shift_x=20), gravity=(0.1, 0.2, 9.8), now=12.2)
    assert flat_res["state"] == LYING_FLAT
    assert flat_res["suppress_all_hazards"] is True
    assert flat_res["double_haptic"] is True
    assert flat_res["speak_msg"] == "Phone is lying flat."

    # Verify compass_heading gravity extraction handles IP Webcam /sensors.json payload
    vec = extract_ipwebcam_gravity({"gravity": {"data": [[1000, [0.1, 0.2, 9.79]]]}})
    assert vec == (0.1, 0.2, 9.79)
    hp = HeadingProvider(camera_url="http://127.0.0.1:8080/video")
    assert hp.get_latest_gravity() is None


def test_too_dark_requires_high_yolo_conf_and_yolo_for_wall_and_hud_and_tts():
    mon = CameraHealthMonitor(smooth_sec=1.0, too_dark_yolo_conf=0.60)
    dark_a = _make_dark_structured_frame()
    dark_b = dark_a.copy()
    cv2.rectangle(dark_b, (10, 10), (35, 35), (42, 42, 42), -1)  # Ensure frames aren't identical

    assert mon.update(dark_a, now=0.0)["state"] == HEALTHY
    td = mon.update(dark_b, now=1.2)
    assert td["state"] == TOO_DARK
    assert td["suppress_all_hazards"] is False
    assert td["suppress_path_clear"] is True
    assert td["too_dark_mode"] is True
    assert td["min_yolo_conf"] == 0.60
    assert td["require_yolo_for_wall"] is True
    assert td["speak_msg"] == "Too dark for the camera."
    assert td["double_haptic"] is True

    # HUD renders camera state cleanly even on None/paused frames
    canvas = draw_camera_health_hud(None, BLOCKED, hud_text="OUTDOOR | Camera blocked. Alerts paused", ts_str="12:00:00.000")
    assert canvas.shape == (480, 640, 3)

    # All 5 new camera health phrases are in alert vocabulary & cached in tts_cache/
    cfg = config_manager.load_config()
    cf = config_manager.get_campus_files("siddaganga_mutt", config_data=cfg)
    vocab = set(assistant.build_alert_vocabulary(cfg, destinations_path=cf["destinations_file"], graph_path=cf["graph_file"]))
    expected_phrases = [
        "Camera blocked.",
        "Too dark for the camera.",
        "Camera not updating.",
        "Phone is lying flat.",
        "Camera clear.",
    ]
    for phrase in expected_phrases:
        assert phrase in vocab
        p = assistant.get_tts_cache_path(phrase, cache_dir=assistant.TTS_CACHE_DIR)
        assert os.path.exists(p) and os.path.getsize(p) > 0, f"Missing TTS cache for '{phrase}': {p}"


def test_safety_messages_use_hazard_priority_interrupt_startup_and_never_drop_stale():
    import queue
    import time
    from unittest import mock

    while not assistant.tts_queue.empty():
        try:
            assistant.tts_queue.get_nowait()
        except queue.Empty:
            break

    # 1. Enqueue low-priority startup speech and simulate active startup playback
    assistant.speak("Jarvis online.", allow_network=False, priority=assistant.PRIORITY_SYSTEM)
    assert assistant.tts_queue.qsize() == 1
    assistant.is_speaking = True
    assistant.current_tts_priority = assistant.PRIORITY_SYSTEM

    with mock.patch.object(assistant.pygame.mixer.music, "get_busy", return_value=True), \
         mock.patch.object(assistant.pygame.mixer.music, "stop") as mock_stop:
        assistant.speak("Camera blocked.", allow_network=False, priority=assistant.PRIORITY_NAV)
        mock_stop.assert_called_once()

    items = []
    while not assistant.tts_queue.empty():
        items.append(assistant.tts_queue.get_nowait())
    assistant.is_speaking = False
    assistant.current_tts_priority = 99

    # Startup speech dropped; "Camera blocked." promoted to PRIORITY_HAZARD
    assert len(items) == 1
    assert items[0][0] == assistant.PRIORITY_HAZARD
    assert items[0][2] == "Camera blocked."

    # 2. Persistent safety phrases queued > 2 s must NOT be dropped as stale in tts_loop
    played_paths = []
    fake_offline = mock.MagicMock()
    fake_offline.getProperty.return_value = []
    fake_pyttsx3 = mock.MagicMock()
    fake_pyttsx3.init.return_value = fake_offline
    fake_offline.say.side_effect = lambda _t: setattr(assistant, "quit_flag", True)

    old_ts = time.perf_counter() - 4.0
    for phrase in ("Camera blocked.", "Camera not updating.", "Phone is lying flat.", "GPS not connected."):
        assistant._enqueue_tts(phrase, allow_network=False, priority=assistant.PRIORITY_HAZARD, enqueued_at=old_ts)
    assistant._enqueue_tts("sentinel_exit", allow_network=False, priority=assistant.PRIORITY_SYSTEM, enqueued_at=time.perf_counter())

    assistant.quit_flag = False
    with mock.patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}), \
         mock.patch.object(assistant.pygame.mixer.music, "load", side_effect=lambda p: played_paths.append(p)), \
         mock.patch.object(assistant.pygame.mixer.music, "play"), \
         mock.patch.object(assistant.pygame.mixer.music, "get_busy", return_value=False), \
         mock.patch.object(assistant.pygame.mixer.music, "unload"):
        try:
            assistant.tts_loop()
        finally:
            assistant.quit_flag = False

    assert len(played_paths) == 4, played_paths
