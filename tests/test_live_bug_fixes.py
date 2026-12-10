import os
import queue
import sys
import tempfile
import wave
from unittest import mock

import av
import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assistant
from route_optimizer import RouteOptimizer
from turn_by_turn import TurnByTurnNavigator


def _drain_tts_queue():
    items = []
    while True:
        try:
            items.append(assistant.tts_queue.get_nowait())
        except queue.Empty:
            break
    return items


def test_tts_single_file_vocab_dedup_stale_drop_and_silence_trim(tmp_path):
    # 1. All complete alert combinations use comma-separated phrasing and are in vocabulary
    vocab = set(assistant.build_alert_vocabulary(assistant.APP_CONFIG))
    assert "Stop, wall ahead, 3 steps." in vocab
    assert "Stop, door ahead, 5 steps." in vocab
    assert "Stop, wall ahead, very close." in vocab
    assert "Move right, car left, 4 steps." in vocab
    assert "Move left, person right, 1 step." in vocab
    assert "Caution, surface change ahead." in vocab

    # 2. speak() enqueues complete hazard sentence as ONE item and deduplicates identical queued hazards
    _drain_tts_queue()
    assistant.speak("Stop, wall ahead, 3 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
    assistant.speak("Stop, wall ahead, 3 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
    items = _drain_tts_queue()
    assert len(items) == 1
    assert items[0][0] == assistant.PRIORITY_HAZARD
    assert items[0][2] == "Stop, wall ahead, 3 steps."

    # 3. Stale hazard (> 2.0 s in queue) is dropped before playback in tts_loop
    _drain_tts_queue()
    assistant.quit_flag = False
    played_paths = []
    fake_offline = mock.MagicMock()
    fake_offline.getProperty.return_value = []
    fake_pyttsx3 = mock.MagicMock()
    fake_pyttsx3.init.return_value = fake_offline

    def stop_on_say(_txt):
        assistant.quit_flag = True

    fake_offline.say.side_effect = stop_on_say

    import time
    old_ts = time.perf_counter() - 2.5
    assistant._enqueue_tts("Stop, wall ahead, 3 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD, enqueued_at=old_ts)
    assistant._enqueue_tts("sentinel_exit", allow_network=False, priority=assistant.PRIORITY_SYSTEM, enqueued_at=time.perf_counter())

    with mock.patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}), \
         mock.patch.object(assistant.pygame.mixer.music, "load", side_effect=lambda p: played_paths.append(p)), \
         mock.patch.object(assistant.pygame.mixer.music, "play"):
        try:
            assistant.tts_loop()
        finally:
            assistant.quit_flag = False

    assert played_paths == []  # stale hazard > 2.0s was dropped cleanly

    # 4. trim_mp3_silence strips leading/trailing silence from an MP3 via PyAV
    mp3_path = str(tmp_path / "padded.mp3")
    sr = 24000
    lead = np.zeros(int(0.40 * sr), dtype=np.int16)
    t = np.linspace(0, 0.30, int(0.30 * sr), endpoint=False)
    tone = (0.4 * 32767.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)
    trail = np.zeros(int(0.80 * sr), dtype=np.int16)
    pcm = np.concatenate([lead, tone, trail])

    c_out = av.open(mp3_path, mode="w")
    st = c_out.add_stream("libmp3lame", rate=sr)
    st.layout = "mono"
    for i in range(0, len(pcm), 1152):
        af = av.AudioFrame.from_ndarray(pcm[i : i + 1152].reshape(1, -1), format="s16", layout="mono")
        af.sample_rate = sr
        for pkt in st.encode(af):
            c_out.mux(pkt)
    for pkt in st.encode(None):
        c_out.mux(pkt)
    c_out.close()

    def _mp3_dur_ms(path):
        c = av.open(path)
        res = av.AudioResampler(format="s16", layout="mono")
        tot = sum(rf.samples for fr in c.decode(audio=0) for rf in res.resample(fr))
        c.close()
        return tot / float(sr) * 1000.0

    before_ms = _mp3_dur_ms(mp3_path)
    changed = assistant.trim_mp3_silence(mp3_path)
    after_ms = _mp3_dur_ms(mp3_path)
    assert changed is True
    assert before_ms > 1300.0
    assert 250.0 <= after_ms <= 500.0


def test_obstacle_stabilizer_prevents_flip_flop():
    stab = assistant.ObstacleStabilizer(streak_required=5, urgent_steps=2, risk_margin=0.20, repeat_cooldown=8.0)

    # Alternate two static objects per frame: Wall (3 steps, risk 81.9) and Door (5 steps, risk 19.5)
    spoken_types = []
    last_spoken_type = None
    for f in range(30):
        if f % 2 == 0:
            obs_type, steps, risk = "Wall", 3, 81.9
        else:
            obs_type, steps, risk = "door", 5, 19.5
        detected, active = stab.update(
            True,
            obs_type=obs_type,
            steps=steps,
            location="ahead",
            command="Stop",
            risk_score=risk,
            time_since_last_spoken=1.6,
        )
        assert detected is True
        if active["obs_type"] != last_spoken_type:
            spoken_types.append(active["obs_type"])
            last_spoken_type = active["obs_type"]

    # Two static objects alternating every frame must NOT flip-flop
    assert spoken_types == ["Wall"]

    # Now switch cleanly only after 5 consecutive top-ranked frames (at most 1 switch per 5 frames)
    stab.reset()
    stab.update(True, obs_type="Wall", steps=3, risk_score=80.0, time_since_last_spoken=0.0)
    switches = 0
    prev = "Wall"
    for f in range(15):
        cand = "door" if (f // 5) % 2 == 0 else "Wall"
        _, active = stab.update(True, obs_type=cand, steps=4, risk_score=80.0, time_since_last_spoken=1.0)
        if active["obs_type"] != prev:
            switches += 1
            prev = active["obs_type"]
    # 15 frames = at most 3 windows of 5 consecutive frames -> <= 3 switches (1 per 5 frames max)
    assert 1 <= switches <= 3

    # Immediate switch on <= 2 steps OR > 20% risk jump
    stab.reset()
    stab.update(True, obs_type="door", steps=4, risk_score=50.0, time_since_last_spoken=0.1)
    _, active_risk = stab.update(True, obs_type="car", steps=5, risk_score=65.0, time_since_last_spoken=0.2)
    assert active_risk["obs_type"] == "car"

    stab.reset()
    stab.update(True, obs_type="Wall", steps=4, risk_score=90.0, time_since_last_spoken=0.1)
    _, active_urgent = stab.update(True, obs_type="bench", steps=2, risk_score=70.0, time_since_last_spoken=0.2)
    assert active_urgent["obs_type"] == "bench"


def test_command_routing_six_nav_and_six_gemini(tmp_path):
    ro = RouteOptimizer(osm_file="siddaganga.osm")
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path="destinations.json",
        log_path=str(tmp_path / "nav_log.csv"),
    )

    nav_phrases = [
        ("take me to dining hall", "nav"),
        ("go to post office", "nav"),
        ("navigate to library", "nav"),
        ("guide me to blind school", "nav"),
        ("where am i", "nav"),
        ("list places", "nav"),
        ("stop navigation", "nav"),
        ("repeat", "nav"),
        ("calibrate steps", "calibrate_start"),
    ]
    for phrase, expected_target in nav_phrases:
        target, _payload = assistant.route_user_command(phrase, nav, loc=None, calibration_active=False)
        assert target == expected_target, (phrase, target)

    # "done" routes to calibration only while calibration is active
    assert assistant.route_user_command("done", nav, calibration_active=True)[0] == "calibrate_done"
    assert assistant.route_user_command("done", nav, calibration_active=False)[0] == "gemini"

    gemini_phrases = [
        "Can you find my wallet?",
        "Find the nearest exit door please",
        "What is in front of me?",
        "Read the signboard ahead",
        "Route my way around that puddle",
        "Is there anyone standing to my left?",
    ]
    for phrase in gemini_phrases:
        target, _payload = assistant.route_user_command(phrase, nav, loc=None, calibration_active=False)
        assert target == "gemini", (phrase, target)


def test_no_path_is_clear_flicker_and_10s_repeat_cooldown():
    stab = assistant.ObstacleStabilizer(
        streak_required=5,
        urgent_steps=2,
        risk_margin=0.20,
        repeat_cooldown=10.0,
        hazard_cooldown=1.5,
        clear_delay_s=3.0,
    )

    events = []

    def step(t, detected, obs_type="Large structure", steps=3, loc="right", cmd="Move left", risk=75.0):
        res = stab.evaluate_alert(
            detected,
            obs_type=obs_type if detected else None,
            steps=steps,
            location=loc,
            command=cmd,
            risk_score=risk,
            now=t,
            safe_floor_ok=True,
            has_bad_floor=False,
        )
        if res["action"] in ("hazard", "clear"):
            events.append((t, res["action"], res["msg"]))
        return res

    # t=0.0: Initial hazard spoken
    step(0.0, True, "Large structure", 3, "right", "Move left", 75.0)
    # Flickers absent for 1.2s and 1.8s (< 3.0s) interleaved with detections at 3..4 steps (< 10s)
    step(1.2, False)
    step(2.4, False)  # only 1.2s absent -> must NOT say Path is clear
    step(2.8, True, "Large structure", 3, "right", "Move left", 75.0)  # must NOT repeat (< 10s, not closer)
    step(3.5, False)
    step(5.0, False)  # only 1.5s absent -> must NOT say Path is clear
    step(5.5, True, "Large structure", 4, "right", "Move left", 60.0)  # farther -> must NOT repeat (< 10s)

    assert len(events) == 1 and events[0][2] == "Move left, large structure right, 3 steps.", events

    # Getting closer (< last_spoken_distance) before 10s IS allowed after hazard_cooldown
    step(7.2, True, "Large structure", 2, "right", "Move left", 95.0)
    assert len(events) == 2 and "2 steps." in events[1][2], events

    # Same hazard stays at 2 steps for another 8s (< 10s) -> NOT repeated
    step(12.0, True, "Large structure", 2, "right", "Move left", 95.0)
    assert len(events) == 2

    # Disappears continuously >= 3.0s -> "Path is clear." spoken ONCE
    step(13.0, False)
    step(15.5, False)  # 2.5s absent -> still silent
    assert len(events) == 2
    step(16.1, False)  # 3.1s absent -> speaks Path is clear ONCE
    step(20.0, False)
    assert len(events) == 3 and events[2] == (16.1, "clear", "Path is clear."), events
