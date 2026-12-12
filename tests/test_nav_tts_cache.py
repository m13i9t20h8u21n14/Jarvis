import json
import os
import queue
import sys
import tempfile
from unittest import mock

import pytest

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import assistant


def _drain_tts_queue():
    items = []
    while True:
        try:
            items.append(assistant.tts_queue.get_nowait())
        except queue.Empty:
            break
    return items


def test_nav_vocabulary_covers_all_destinations_and_step_ranges():
    with open("destinations.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    destinations = data["destinations"]

    assert len(destinations) == 14
    vocab = set(assistant.build_nav_vocabulary("destinations.json"))

    expected_steps = list(range(1, 31)) + list(range(40, 501, 10)) + list(range(600, 5001, 100))
    assert list(assistant.NAV_STEP_VALUES) == expected_steps

    # Static and turn phrases for every N in 1-30 and 40-500 by tens
    assert "Turn left now." in vocab
    assert "Turn right now." in vocab
    assert "Make a U-turn now." in vocab
    assert "Continue straight." in vocab
    assert "Starting." in vocab
    assert "Recalculating." in vocab
    assert "Waiting for location." in vocab
    assert "Navigation is only available inside Siddaganga Mutt." in vocab

    for n in expected_steps:
        unit = "step" if n == 1 else "steps"
        assert f"In {n} {unit}, turn left." in vocab
        assert f"In {n} {unit}, turn right." in vocab
        assert f"In {n} {unit}, make a U-turn." in vocab
        assert f"{n} {unit}." in vocab

    # Every building in destinations.json
    for info in destinations:
        spoken = info.get("spoken_name") or info.get("osm_name") or ""
        assert spoken
        assert f"{spoken}." in vocab
        assert f"to {spoken}." in vocab
        if info.get("natural") == "water":
            assert f"You are near {spoken}." in vocab
        else:
            assert f"You have arrived at {spoken}." in vocab

    # Named campus roads from campus_graph.json + Gadduge disambiguation prompt
    assert "onto Dining Hall Road." in vocab
    assert "onto Post office road." in vocab
    assert "Did you mean Shivakumar Swamiji Gadduge or Shri Atavi Shivayogi Gadduge?" in vocab
    assert "Water tank ahead in about 20 steps, slow down." in vocab
    assert "You are near Kalyani. Caution: water tank ahead. Stop here." in vocab
    assert "Main Gate." in vocab
    assert "GPS connected." in vocab
    assert "GPS not connected." in vocab
    assert "Say take me to, then a place name." in vocab
    assert "Or say list places." in vocab
    assert "Say list places to hear them." in vocab
    assert "Say the place name again." in vocab
    assert "Did you mean Kalyani? Say yes or no." in vocab
    assert "Waiting for GPS." in vocab
    assert "GPS signal too weak. Move to open sky and try again." in vocab
    assert "You are about." in vocab
    assert "outside Siddaganga Mutt." in vocab
    names_str = ", ".join(d.get("spoken_name") or d.get("osm_name") for d in destinations)
    assert f"Campus destinations are: {names_str}." in vocab

    alert_vocab = set(assistant.build_alert_vocabulary(assistant.APP_CONFIG))
    for startup_line in ("Jarvis online.", "Nav only mode.", "Say Jarvis.", "Say Hey Jarvis."):
        assert startup_line in alert_vocab


def test_build_alert_vocabulary_includes_nav_vocabulary():
    vocab = set(assistant.build_alert_vocabulary(assistant.APP_CONFIG))
    nav_vocab = set(assistant.build_nav_vocabulary("destinations.json"))
    assert nav_vocab.issubset(vocab)


def test_quantize_nav_steps():
    assert assistant.quantize_nav_steps(1) == 1
    assert assistant.quantize_nav_steps(18) == 18
    assert assistant.quantize_nav_steps(30) == 30
    assert assistant.quantize_nav_steps(34) == 30
    assert assistant.quantize_nav_steps(36) == 40
    assert assistant.quantize_nav_steps(243) == 240
    assert assistant.quantize_nav_steps(496) == 500
    assert assistant.quantize_nav_steps(720) == 700
    assert assistant.quantize_nav_steps(1260) == 1300


def test_decompose_tts_fragments_composes_from_cached_pieces(tmp_path):
    cached_phrases = [
        "Dining Hall.",
        "240 steps.",
        "Starting.",
        "Continue straight.",
        "240 steps",
        "to Dining Hall.",
        "In 20 steps, turn right.",
        "Turn right now.",
        "Dining Hall entrance.",
        "18 steps.",
        "To your left.",
    ]
    for phrase in cached_phrases:
        p = assistant.get_tts_cache_path(phrase, cache_dir=str(tmp_path))
        with open(p, "wb") as f:
            f.write(b"fake-mp3")

    orig_decompose = assistant.decompose_tts_fragments
    with mock.patch.object(
        assistant,
        "decompose_tts_fragments",
        side_effect=lambda s: orig_decompose(s, cache_dir=str(tmp_path)),
    ):
        # 1. "<building>. <N> steps. Starting."
        _drain_tts_queue()
        assistant.speak("Dining Hall. 243 steps. Starting.", allow_network=False, priority=assistant.PRIORITY_NAV)
        items = _drain_tts_queue()
        assert [item[2] for item in items] == ["Dining Hall.", "240 steps.", "Starting."]
        assert all(item[4] is False for item in items)

    # 2. "Continue straight. <N> steps to <building>."
    assert orig_decompose("243 steps to Dining Hall.", cache_dir=str(tmp_path)) == [
        "240 steps.",
        "to Dining Hall.",
    ]

    # 3. "In <N> steps, turn right onto <road>." -> cached turn fragment + uncached road fragment
    frags = orig_decompose("In 20 steps, turn right onto Dining Hall Road.", cache_dir=str(tmp_path))
    assert frags == ["In 20 steps, turn right.", "onto Dining Hall Road."]

    # 4. "Turn right onto <road> now." -> cached turn-now fragment + uncached road fragment
    frags_now = orig_decompose("Turn right onto Dining Hall Road now.", cache_dir=str(tmp_path))
    assert frags_now == ["Turn right now.", "onto Dining Hall Road."]

    # 5. Last-leg approach: "<building> entrance, <N> steps <rel_dir>."
    frags_last = orig_decompose("Dining Hall entrance, 18 steps to your left.", cache_dir=str(tmp_path))
    assert frags_last == ["Dining Hall entrance.", "18 steps.", "To your left."]

    # 6. Geofence outside distance decomposes into quantized cached fragments
    frags_out = orig_decompose("You are about 143 metres outside Siddaganga Mutt.", cache_dir=str(tmp_path))
    assert frags_out == ["You are about.", "140 metres.", "outside Siddaganga Mutt."]

    # 7. Start walk, clock-face turns, bear cues, and clock-face where-am-i/how-far decompose cleanly
    assert "Bear left." in assistant.build_nav_vocabulary("destinations.json")
    assert "Bear right." in assistant.build_nav_vocabulary("destinations.json")
    assert "Turn around." in assistant.build_nav_vocabulary("destinations.json")
    assert "12 o'clock." in assistant.build_nav_vocabulary("destinations.json")
    assert "Compass readings are unstable. Calibrate compass." in assistant.build_nav_vocabulary("destinations.json")

    assert orig_decompose("Walk straight, 243 steps to the next turn.", cache_dir=str(tmp_path)) == [
        "Walk straight.",
        "240 steps.",
        "to the next turn.",
    ]
    assert orig_decompose("In 20 steps, turn right onto Dining Hall Road, 3 o'clock.", cache_dir=str(tmp_path)) == [
        "In 20 steps, turn right.",
        "onto Dining Hall Road.",
        "3 o'clock.",
    ]
    assert orig_decompose("City Central Library is at 2 o'clock, 183 steps from you.", cache_dir=str(tmp_path)) == [
        "City Central Library is at.",
        "2 o'clock.",
        "180 steps.",
        "From you.",
    ]
    assert orig_decompose("City Central Library is at 2 o'clock, 183 steps.", cache_dir=str(tmp_path)) == [
        "City Central Library is at.",
        "2 o'clock.",
        "180 steps.",
    ]


def test_tts_loop_uses_cache_and_falls_back_to_pyttsx3_only_outside_set(tmp_path):
    cached_phrase = "Continue straight."
    cached_path = assistant.get_tts_cache_path(cached_phrase, cache_dir=str(tmp_path))
    with open(cached_path, "wb") as f:
        f.write(b"fake-mp3")

    fake_offline = mock.MagicMock()
    fake_offline.getProperty.return_value = []
    fake_pyttsx3 = mock.MagicMock()
    fake_pyttsx3.init.return_value = fake_offline

    played_files = []
    orig_get_cache_path = assistant.get_tts_cache_path

    def fake_run_and_wait():
        assistant.quit_flag = True

    fake_offline.runAndWait.side_effect = fake_run_and_wait

    assistant.quit_flag = False
    _drain_tts_queue()

    with mock.patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}), \
         mock.patch.object(assistant, "get_tts_cache_path", side_effect=lambda t: orig_get_cache_path(t, cache_dir=str(tmp_path))), \
         mock.patch.object(assistant.pygame.mixer.music, "load", side_effect=lambda p: played_files.append(p)), \
         mock.patch.object(assistant.pygame.mixer.music, "play"), \
         mock.patch.object(assistant.pygame.mixer.music, "get_busy", return_value=False), \
         mock.patch.object(assistant.pygame.mixer.music, "unload"), \
         mock.patch("edge_tts.Communicate") as mock_edge:
        assistant._enqueue_tts(cached_phrase, allow_network=False, priority=assistant.PRIORITY_NAV)
        assistant._enqueue_tts("onto Uncached Campus Road.", allow_network=False, priority=assistant.PRIORITY_NAV)
        try:
            assistant.tts_loop()
        finally:
            assistant.quit_flag = False

    assert played_files == [cached_path]
    mock_edge.assert_not_called()
    fake_offline.say.assert_called_once_with("onto Uncached Campus Road.")
    fake_offline.runAndWait.assert_called_once()


def test_tts_playback_lock_interrupts_pyttsx3_and_logs_fallback_csv(tmp_path):
    """
    Verify:
      1. pygame and pyttsx3 share tts_playback_lock so neither overlaps the other.
      2. PRIORITY_HAZARD interrupts an active pyttsx3 utterance via offline_engine.stop().
      3. Every pyttsx3 fallback logs (time, phrase, reason) to tts_fallback.csv.
      4. Field-test missed confirmation/drift phrases exist in alert vocabulary and tts_cache/.
    """
    import csv
    import threading
    import time

    cached_phrase = "Continue straight."
    cached_path = assistant.get_tts_cache_path(cached_phrase, cache_dir=str(tmp_path))
    with open(cached_path, "wb") as f:
        f.write(b"fake-mp3")

    fallback_csv = tmp_path / "tts_fallback.csv"
    active_engines = []
    overlap_detected = []
    state_lock = threading.Lock()

    fake_offline = mock.MagicMock()
    fake_offline.getProperty.return_value = []
    stopped_event = threading.Event()

    def fake_stop():
        stopped_event.set()

    def fake_run_and_wait():
        with state_lock:
            active_engines.append("pyttsx3")
            if "pygame" in active_engines:
                overlap_detected.append("pyttsx3_during_pygame")
        stopped_event.wait(timeout=0.05)
        with state_lock:
            active_engines.remove("pyttsx3")

    def fake_music_play():
        with state_lock:
            active_engines.append("pygame")
            if "pyttsx3" in active_engines:
                overlap_detected.append("pygame_during_pyttsx3")
        time.sleep(0.03)
        with state_lock:
            active_engines.remove("pygame")
        assistant.quit_flag = True

    fake_offline.stop.side_effect = fake_stop
    fake_offline.runAndWait.side_effect = fake_run_and_wait
    fake_pyttsx3 = mock.MagicMock()
    fake_pyttsx3.init.return_value = fake_offline

    orig_get_cache_path = assistant.get_tts_cache_path
    orig_play_pyttsx3 = assistant._play_pyttsx3_locked

    def spy_play_pyttsx3(eng, txt, enq, reason="cache_miss", log_path=None):
        return orig_play_pyttsx3(eng, txt, enq, reason=reason, log_path=str(fallback_csv))

    assistant.quit_flag = False
    _drain_tts_queue()

    with mock.patch.dict(sys.modules, {"pyttsx3": fake_pyttsx3}), \
         mock.patch.object(assistant, "get_tts_cache_path", side_effect=lambda t: orig_get_cache_path(t, cache_dir=str(tmp_path))), \
         mock.patch.object(assistant, "_play_pyttsx3_locked", side_effect=spy_play_pyttsx3), \
         mock.patch.object(assistant.pygame.mixer.music, "load"), \
         mock.patch.object(assistant.pygame.mixer.music, "play", side_effect=fake_music_play), \
         mock.patch.object(assistant.pygame.mixer.music, "get_busy", return_value=False), \
         mock.patch.object(assistant.pygame.mixer.music, "unload"):
        # Uncached phrase triggers pyttsx3 + fallback CSV, followed by cached phrase under lock
        assistant._enqueue_tts("Some uncached custom line.", allow_network=False, priority=assistant.PRIORITY_NAV)
        assistant._enqueue_tts(cached_phrase, allow_network=False, priority=assistant.PRIORITY_NAV)
        try:
            assistant.tts_loop()
        finally:
            assistant.quit_flag = False

    assert overlap_detected == [], f"Simultaneous voice overlap detected: {overlap_detected}"
    assert fallback_csv.exists()
    with open(fallback_csv, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time", "phrase", "reason"]
    assert rows[1][1] == "Some uncached custom line." and rows[1][2] == "cache_miss"

    # Hazard interruption stops active pyttsx3 engine cleanly
    interrupted_offline = mock.MagicMock()
    assistant._active_offline_engine = interrupted_offline
    assistant.is_speaking = True
    assistant.current_tts_priority = assistant.PRIORITY_NAV
    try:
        assistant.speak("Stop, wall ahead, 2 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
        interrupted_offline.stop.assert_called_once()
    finally:
        assistant._active_offline_engine = None
        assistant.is_speaking = False
        assistant.current_tts_priority = 99
        _drain_tts_queue()

    # Added field-test phrases must be present in alert vocabulary
    vocab = set(assistant.build_alert_vocabulary(assistant.APP_CONFIG))
    for expected in (
        "Did you mean city library? Say yes or no.",
        "Did you mean beacon on? Say yes or no.",
        "Drifting right. Step left.",
        "Drifting left. Step right.",
        "Walk twenty steps and say done.",
    ):
        assert expected in vocab, expected
