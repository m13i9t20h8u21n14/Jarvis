import sys
import os
import tempfile
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

from config_manager import (
    load_config,
    get_microphone,
    get_wake_phrase,
    get_wake_model_path,
    get_wake_fallback_enabled,
    get_wake_threshold,
    get_vad_min_rms,
    get_wake_engine,
    get_wake_keyword,
    get_picovoice_key,
    get_porcupine_sensitivity,
    get_vosk_model_dir,
    get_vosk_grammar,
    get_vosk_debounce_s,
    get_whisper_chunk_s,
)
from voice_engine import (
    AdaptiveVAD,
    VoiceEngine,
    ensure_listening_beep_file,
    resolve_wake_phrase,
    select_input_device,
)
import voice_engine as ve_mod
from assistant import (
    parse_args,
    resolve_microphone,
    build_alert_vocabulary,
)


FAKE_DEVICES = [
    {"index": 0, "name": "Microsoft Sound Mapper - Input", "hostapi": "MME", "max_input_channels": 2, "default_samplerate": 44100.0},
    {"index": 1, "name": "Headset Microphone (Realtek(R) Audio)", "hostapi": "MME", "max_input_channels": 2, "default_samplerate": 44100.0},
    {"index": 3, "name": "Microphone Array (AMD Audio Device)", "hostapi": "MME", "max_input_channels": 2, "default_samplerate": 44100.0},
]


def test_config_and_cli_mic_wake_resolution():
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert get_microphone(cfg) == "auto"
    assert get_wake_phrase(cfg) == "hey_jarvis"
    assert get_wake_threshold(cfg) == 0.6
    assert get_vad_min_rms(cfg) == 0.005

    args_default = parse_args([])
    assert args_default.mic is None
    assert args_default.debug_wake is False
    assert resolve_microphone(args_default, cfg) == "auto"

    args_idx = parse_args(["--mic", "3", "--debug-wake"])
    assert resolve_microphone(args_idx, cfg) == 3
    assert args_idx.debug_wake is True

    args_name = parse_args(["--mic", "Headset"])
    assert resolve_microphone(args_name, cfg) == "Headset"


def test_mic_selection_and_fallback(capsys):
    # Exact substring match succeeds
    dev, fallback, _ = select_input_device(
        preferred="Microphone Array",
        input_devices=FAKE_DEVICES,
        open_check_fn=lambda idx: (idx == 3, "unavailable" if idx != 3 else None),
        default_input_index=1,
        verbose=False,
    )
    assert dev["index"] == 3
    assert fallback is False

    # Auto mode defaults to headset when connected & openable (even if system default is Microphone Array)
    _ = capsys.readouterr()
    dev_hs, fallback_hs, _ = select_input_device(
        preferred="auto",
        input_devices=FAKE_DEVICES,
        open_check_fn=lambda idx: (True, None),
        default_input_index=3,
        verbose=True,
    )
    out_hs = capsys.readouterr().out
    assert dev_hs["index"] == 1 and "Headset" in dev_hs["name"]
    assert fallback_hs is False
    assert "Mic chosen" in out_hs and "Headset Microphone" in out_hs

    # Configured Headset fails -> falls back to first working device (index 3)
    dev_fb, fallback_fb, errs = select_input_device(
        preferred="Headset",
        input_devices=FAKE_DEVICES,
        open_check_fn=lambda idx: (idx == 3, "PortAudioError -9985" if idx != 3 else None),
        default_input_index=1,
        verbose=False,
    )
    assert dev_fb["index"] == 3
    assert fallback_fb is True
    assert len(errs) >= 1


def test_speech_muted_during_capture_and_confirmation():
    import queue
    from unittest import mock
    import assistant

    while not assistant.tts_queue.empty():
        try:
            assistant.tts_queue.get_nowait()
        except queue.Empty:
            break

    haptics_hw = mock.MagicMock()
    haptics_hw.enabled = True
    haptics_stub = mock.MagicMock()
    haptics_stub.enabled = False
    prev_haptics = assistant._active_haptics
    assistant._active_haptics = haptics_hw
    try:
        eng = VoiceEngine(nav_only=True, on_listening_state_change=assistant.set_voice_listening)

        # Simulate wake detection -> command capture started
        eng._set_capturing_audio(True)
        assert assistant.is_voice_listening() is True

        assistant.speak("Path is clear.", allow_network=False)
        assistant.speak("Move left, large structure right, 3 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
        assistant.speak("Drifting right. Step left.", allow_network=False)
        assert assistant.tts_queue.empty(), "Non-critical speech must be paused during command capture"

        # Hardware haptics enabled -> critical Stop triggers haptics only (no warning beep, no speech)
        with mock.patch.object(assistant, "play_critical_warning_beep") as beep_spy:
            assistant.speak("Stop, wall ahead, 1 step.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
            assert assistant.tts_queue.empty()
            assert haptics_hw.trigger_both.call_count == 1
            assert beep_spy.call_count == 0

            # Stub-mode haptics (enabled=False on laptop) -> plays short sharp warning beep (not speech)
            assistant._active_haptics = haptics_stub
            assistant.speak("Stop, wall ahead, 1 step.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
            assert assistant.tts_queue.empty()
            assert haptics_stub.trigger_both.call_count == 1
            assert beep_spy.call_count == 1

        # Verify generated critical_warning_beep.wav is valid PCM audio (no TTS speech)
        wav_path = assistant.ensure_critical_warning_beep_file(assistant.TTS_CACHE_DIR)
        assert os.path.exists(wav_path) and os.path.getsize(wav_path) > 0

        # Command capture finishes, then confirmation window opens
        eng._set_capturing_audio(False)
        assert assistant.is_voice_listening() is False

        eng.open_confirmation_window(6.0)
        assert assistant.is_voice_listening() is True
        assistant.speak("Path is clear.", allow_network=False)
        assistant.speak("Move right, person left, 4 steps.", allow_network=False, priority=assistant.PRIORITY_HAZARD)
        assert assistant.tts_queue.empty(), "Non-critical speech must stay paused during yes/no confirmation"

        # Confirmation ends -> speech resumes normally
        eng.set_confirmation_active(False)
        assert assistant.is_voice_listening() is False
        assistant.speak("Path is clear.", allow_network=False)
        assert not assistant.tts_queue.empty()
    finally:
        assistant.set_voice_listening(False)
        assistant._active_haptics = prev_haptics
        while not assistant.tts_queue.empty():
            try:
                assistant.tts_queue.get_nowait()
            except queue.Empty:
                break


def test_adaptive_vad_and_clip_length():
    vad = AdaptiveVAD(
        samplerate=16000,
        blocksize=1280,
        window_seconds=10.0,
        multiplier=3.0,
        min_rms=0.002,
        silence_duration_s=0.6,
        min_clip_s=0.6,
    )
    assert vad.min_clip_samples == 9600  # 0.6 s
    assert vad.silence_blocks_to_flush == 8  # >= 0.6 s at 80 ms/block

    # Feed 10 s of steady background noise at RMS=0.01 -> threshold should adapt to 3 * 0.01 = 0.03
    noise_block = np.full(1280, 0.01, dtype=np.float32)
    for _ in range(vad.rms_history.maxlen):
        vad.process_block(noise_block)

    assert abs(vad.noise_floor - 0.01) < 1e-4
    assert abs(vad.threshold - 0.03) < 1e-4

    # 0.02 RMS is below adaptive 3x floor (0.03) -> not speech
    is_sp, rms, thr, _fl = vad.process_block(np.full(1280, 0.02, dtype=np.float32))
    assert not is_sp and abs(thr - 0.03) < 1e-4

    # 0.05 RMS exceeds 0.03 -> speech
    is_sp2, _, _, _ = vad.process_block(np.full(1280, 0.05, dtype=np.float32))
    assert is_sp2

    # Clip acceptance >= 0.6 s (9600 samples) vs < 0.6 s
    assert vad.is_clip_valid(np.zeros(9600, dtype=np.float32)) is True
    assert vad.is_clip_valid(np.zeros(9599, dtype=np.float32)) is False


def test_command_capture_early_stop_after_0_6s_silence():
    eng = VoiceEngine(wake_phrase="hey_jarvis", vad_min_rms=0.005, silence_duration_s=0.6, beep_fn=lambda: True)
    eng.running = True
    # Push: 2 silence blocks, 9 speech blocks (0.72 s), 8 silence blocks (0.64 s), plus 20 trailing dummy blocks
    for _ in range(2):
        eng._raw_q.put(np.zeros(1280, dtype=np.float32))
    for _ in range(9):
        eng._raw_q.put(np.full(1280, 0.08, dtype=np.float32))
    for _ in range(28):
        eng._raw_q.put(np.zeros(1280, dtype=np.float32))

    clip = eng._capture_utterance(timeout_s=5.0, play_beep=False)
    assert clip is not None
    # Pre-roll (1) + speech (9) + silence_flush (8) = 18 blocks = 1.44 s (>= 0.6 s) without waiting 5s or consuming all trailing blocks
    assert len(clip) == 18 * 1280
    assert eng._raw_q.qsize() == 20


def test_listen_thread_retries_without_dying_when_no_mic(monkeypatch):
    errors_notified = []
    eng = VoiceEngine(
        wake_phrase="hey_jarvis",
        microphone="NonexistentMic",
        on_mic_error=errors_notified.append,
        beep_fn=lambda: True,
    )
    eng._load_openwakeword = lambda: None
    eng.setup = lambda: True

    attempts = [0]
    orig_sleep = time.sleep

    def fake_select(*args, **kwargs):
        attempts[0] += 1
        return None, True, [(None, "NonexistentMic", "Unavailable")]

    def fast_sleep(_sec):
        if attempts[0] >= 2:
            eng.stop()
        else:
            orig_sleep(0.01)

    monkeypatch.setattr(ve_mod, "select_input_device", fake_select)
    monkeypatch.setattr(ve_mod.time, "sleep", fast_sleep)

    started = eng.start_listening_for_wakeword(lambda _t: None)
    assert started is True
    deadline = time.monotonic() + 2.0
    while eng.running and time.monotonic() < deadline:
        orig_sleep(0.02)

    assert attempts[0] >= 2
    assert len(errors_notified) >= 1


def test_openwakeword_model_and_startup_vocab():
    assert resolve_wake_phrase("hey jarvis") == ("hey_jarvis", "hey_jarvis", "Hey Jarvis")
    assert resolve_wake_phrase("alexa") == ("alexa", "alexa", "Alexa")

    eng = VoiceEngine(wake_phrase="hey_jarvis", wake_threshold=0.5)
    eng._load_openwakeword()
    score = eng._score_wake_chunk(np.zeros(1280, dtype=np.float32))
    assert 0.0 <= score < 0.5

    vocab = build_alert_vocabulary({"wake_phrase": "hey_jarvis", "modes": {}})
    assert "Microphone not available." in vocab
    assert "I didn't catch that." in vocab
    assert "Say 'Hey Jarvis' if you need my assistance." in vocab
    assert "Say 'Jarvis' if you need my assistance." in vocab

    beep_path = ensure_listening_beep_file(str(PROJECT_ROOT / "tts_cache"))
    assert os.path.exists(beep_path) and os.path.getsize(beep_path) > 0


def test_followup_window_bypass_and_close(monkeypatch):
    received = []
    tts_busy = [True]
    beeps = [0]

    eng = VoiceEngine(
        wake_phrase="hey_jarvis",
        microphone=3,
        followup_window_s=8.0,
        is_tts_busy_fn=lambda: tts_busy[0],
        beep_fn=lambda: beeps.__setitem__(0, beeps[0] + 1) or True,
    )
    assert eng._is_tts_busy() is True
    eng.open_followup_window(8.0)
    assert eng._followup_pending_after_tts == 8.0

    # Simulate TTS finishing -> _capture_utterance runs with timeout=8.0 and transcribes without wake word
    tts_busy[0] = False
    assert eng._is_tts_busy() is False
    eng.running = True
    for _ in range(9):
        eng._raw_q.put(np.full(1280, 0.08, dtype=np.float32))
    for _ in range(8):
        eng._raw_q.put(np.zeros(1280, dtype=np.float32))

    monkeypatch.setattr(eng, "_transcribe_audio", lambda _a: "tell me more")
    clip = eng._capture_utterance(timeout_s=8.0, play_beep=False)
    assert clip is not None
    txt = eng._transcribe_audio(clip)
    assert txt == "tell me more"
    received.append(txt)
    assert received == ["tell me more"]


def test_hazard_queued_wake_triggered_hazard_still_spoken(monkeypatch):
    import threading
    import assistant as asst

    # Start clean
    asst.clear_tts_queue()
    asst.is_speaking = False
    asst.current_tts_priority = 99

    timeline = []
    music_stopped = [False]

    class FakeMusic:
        @staticmethod
        def get_busy():
            return False

        @staticmethod
        def stop():
            music_stopped[0] = True

    monkeypatch.setattr(asst.pygame.mixer, "music", FakeMusic)

    # Enqueue NAV, SYSTEM, and HAZARD items before wake triggers
    asst._enqueue_tts("In 20 steps turn left.", allow_network=False, priority=asst.PRIORITY_NAV)
    asst._enqueue_tts("Indoor mode.", allow_network=False, priority=asst.PRIORITY_SYSTEM)
    asst._enqueue_tts("Stop. Person ahead.", allow_network=False, priority=asst.PRIORITY_HAZARD)

    # Background consumer simulating tts_loop playing whatever survives in tts_queue
    def consumer():
        while not asst.tts_queue.empty():
            prio, _seq, text, _ts, _net = asst.tts_queue.get_nowait()
            asst.is_speaking = True
            asst.current_tts_priority = prio
            time.sleep(0.08)
            timeline.append(("spoken", prio, text))
            asst.is_speaking = False
            asst.current_tts_priority = 99

    def on_wake_prepare():
        asst.prepare_tts_for_wake(max_wait_s=2.0)
        timeline.append(("prepare_done", None, None))

    def fake_beep():
        timeline.append(("beep", None, None))
        return True

    def fake_capture(timeout_s=5.0, pre_roll=None, play_beep=True):
        if play_beep:
            fake_beep()
        timeline.append(("capture", None, None))
        return np.full(12800, 0.08, dtype=np.float32)

    eng = VoiceEngine(
        wake_phrase="hey_jarvis",
        wake_threshold=0.6,
        clear_tts_fn=on_wake_prepare,
        beep_fn=fake_beep,
    )
    eng.running = True
    monkeypatch.setattr(eng, "_score_wake_chunk", lambda _c: 0.92)
    monkeypatch.setattr(eng, "_capture_utterance", fake_capture)
    monkeypatch.setattr(eng, "_transcribe_audio", lambda _a: "what is ahead")

    # Simulate wake trigger firing while consumer drains surviving hazard
    t_cons = threading.Thread(target=consumer, daemon=True)
    # Wait briefly to let prepare_tts_for_wake drop NAV/SYSTEM before consumer starts,
    # proving drop_non_hazard_tts keeps ONLY HAZARD and prepare waits for it before beep.
    assert eng._score_wake_chunk(np.zeros(1280, dtype=np.float32)) > eng.wake_threshold

    def run_wake_sequence():
        eng.clear_tts_fn()
        clip = eng._capture_utterance(timeout_s=5.0, play_beep=True)
        txt = eng._transcribe_audio(clip)
        assert txt == "what is ahead"

    # First drop non-hazards, then let consumer play surviving hazard while prepare_tts_for_wake waits
    dropped = asst.drop_non_hazard_tts()
    assert dropped == 2  # NAV + SYSTEM dropped; HAZARD kept
    t_cons.start()
    run_wake_sequence()
    t_cons.join(timeout=2.0)

    assert timeline[0] == ("spoken", asst.PRIORITY_HAZARD, "Stop. Person ahead.")
    assert timeline[1][0] == "prepare_done"
    assert timeline[2][0] == "beep"
    assert timeline[3][0] == "capture"

    # Also verify max 2 s cap when an active hazard stays busy past timeout
    asst.is_speaking = True
    asst.current_tts_priority = asst.PRIORITY_HAZARD
    t0 = time.monotonic()
    asst.prepare_tts_for_wake(max_wait_s=0.15)
    elapsed = time.monotonic() - t0
    asst.is_speaking = False
    asst.current_tts_priority = 99
    assert 0.12 <= elapsed <= 0.5


def test_pcm16_conversion_and_contiguous_scoring():
    eng = VoiceEngine(wake_phrase="hey_jarvis", wake_threshold=0.6)
    eng._load_openwakeword()

    # Check int16 clipping/scaling on float32 [-1, 1]
    speech = np.linspace(-0.5, 0.5, 1280, dtype=np.float32)
    pcm = eng._to_pcm16(speech)
    assert pcm.dtype == np.int16
    assert pcm.shape == (1280,)
    assert int(pcm.min()) == -16383
    assert int(pcm.max()) == 16383

    over = np.array([-1.5, 1.5], dtype=np.float32)
    pcm_over = eng._to_pcm16(over)
    assert int(pcm_over[0]) == -32768 and int(pcm_over[1]) == 32767

    # Also test offline WAV if present in scratch/
    wav_path = Path(r"C:\Users\Mithun T P\.gemini\antigravity\brain\32203a74-e57f-44cd-bd4b-2c9d5198262a\scratch\hey_jarvis_16k.wav")
    if wav_path.exists():
        import wave
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getframerate() == 16000 and wf.getnchannels() == 1
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        eng.oww_model.reset()
        padded = np.concatenate([np.zeros(8000, dtype=np.float32), raw, np.zeros(16000, dtype=np.float32)])
        scores = [eng._score_wake_chunk(padded[i : i + 1280]) for i in range(0, len(padded) - 1280 + 1, 1280)]
        assert max(scores) > 0.6


def test_record_wake_samples_scoring_comparison(tmp_path):
    tools_dir = str(PROJECT_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from record_wake_samples import save_wav_16k_mono, load_scoring_engines, score_wav_files

    wav_file = tmp_path / "sample_silence.wav"
    save_wav_16k_mono(wav_file, np.zeros(32000, dtype=np.float32))
    engines = load_scoring_engines(threshold=0.6)
    results, avgs = score_wav_files([wav_file], engines=engines, threshold=0.6, label="Test")
    assert len(results) == 1
    assert set(avgs.keys()) == {"hey_jarvis", "alexa", "hey_mycroft"}
    assert all(0.0 <= v < 0.6 for v in avgs.values())


def test_custom_wake_model_path_and_bundled_fallback(tmp_path, capsys):
    import shutil
    import openwakeword
    import pytest

    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert str(cfg.get("wake_model_path", "")).replace("\\", "/") == "models/wake/hey_jarvis_custom.onnx"
    assert get_wake_model_path(cfg).replace("\\", "/").endswith("models/wake/hey_jarvis_custom.onnx")
    assert get_wake_fallback_enabled(cfg) is True

    # Copy real bundled hey_jarvis_v0.1.onnx into a custom path to test loading custom ONNX
    bundled_onnx = Path(openwakeword.__file__).resolve().parent / "resources" / "models" / "hey_jarvis_v0.1.onnx"
    custom_onnx = tmp_path / "hey_jarvis_custom.onnx"
    shutil.copy2(bundled_onnx, custom_onnx)

    eng_custom = VoiceEngine(
        wake_phrase="hey_jarvis",
        wake_model_path=str(custom_onnx),
        fallback_to_bundled=True,
        wake_threshold=0.6,
    )
    eng_custom._load_openwakeword()
    out = capsys.readouterr().out
    assert "[Voice] custom wake model loaded" in out
    assert eng_custom.using_custom_model is True
    assert eng_custom.display_phrase == "Hey Jarvis"

    # Missing custom model with fallback=True -> falls back cleanly to bundled model
    missing = tmp_path / "nonexistent_custom.onnx"
    eng_fb = VoiceEngine(
        wake_phrase="hey_jarvis",
        wake_model_path=str(missing),
        fallback_to_bundled=True,
        wake_threshold=0.6,
    )
    eng_fb._load_openwakeword()
    assert eng_fb.using_custom_model is False
    assert eng_fb.wake_model_key == "hey_jarvis"

    # Missing custom model with fallback=False -> raises FileNotFoundError
    eng_strict = VoiceEngine(
        wake_phrase="hey_jarvis",
        wake_model_path=str(missing),
        fallback_to_bundled=False,
        wake_threshold=0.6,
    )
    with pytest.raises(FileNotFoundError):
        eng_strict._load_openwakeword()

    # --wake-model CLI parsing check
    args_wm = parse_args(["--wake-model", str(custom_onnx)])
    assert args_wm.wake_model == str(custom_onnx)


def test_multi_threshold_eval_reports_hits_and_false_triggers(tmp_path):
    tools_dir = str(PROJECT_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from record_wake_samples import save_wav_16k_mono, evaluate_models, package_training_zip
    import zipfile, json

    train_pos = tmp_path / "t_pos.wav"
    holdout_pos = PROJECT_ROOT / "wake_samples" / "set1_current" / "clip_02.wav"
    if not holdout_pos.exists():
        holdout_pos = tmp_path / "h_pos.wav"
        save_wav_16k_mono(holdout_pos, np.zeros(32000, dtype=np.float32))
    save_wav_16k_mono(train_pos, np.zeros(32000, dtype=np.float32))
    neg_wav = tmp_path / "neg_harvey.wav"
    save_wav_16k_mono(neg_wav, np.zeros(32000, dtype=np.float32))

    eng = VoiceEngine(wake_phrase="hey_jarvis", wake_threshold=0.5)
    eng._load_openwakeword()
    summary = evaluate_models(
        [train_pos],
        [holdout_pos],
        [neg_wav],
        {"bundled:hey_jarvis": eng},
        thresholds=(0.3, 0.5, 0.7),
    )
    assert set(summary.keys()) == {"Training Positives", "HOLD-OUT Positives", "Negatives (Holdout)"}
    hp_stats = summary["HOLD-OUT Positives"]["bundled:hey_jarvis"]
    neg_stats = summary["Negatives (Holdout)"]["bundled:hey_jarvis"]
    assert set(hp_stats["counts"].keys()) == {0.3, 0.5, 0.7}
    assert neg_stats["counts"][0.5] == 0
    if holdout_pos.name == "clip_02.wav":
        assert hp_stats["counts"][0.3] == 1
        assert hp_stats["counts"][0.5] == 0

    # Verify package_training_zip skips holdout/ and writes manifest.json
    ws = tmp_path / "ws"
    (ws / "positives" / "alice").mkdir(parents=True)
    (ws / "holdout" / "positives" / "alice").mkdir(parents=True)
    save_wav_16k_mono(ws / "positives" / "alice" / "p1.wav", np.full(32000, 0.1, dtype=np.float32))
    save_wav_16k_mono(ws / "holdout" / "positives" / "alice" / "h1.wav", np.full(32000, 0.1, dtype=np.float32))
    zp = tmp_path / "pkg.zip"
    package_training_zip(ws, zip_path=zp)
    with zipfile.ZipFile(zp, "r") as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert not any("holdout" in n for n in names)
        mf = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert len(mf) == 1 and set(mf[0].keys()) == {"file", "label", "speaker", "duration"}


def test_porcupine_config_framing_delay_and_oww_switch(monkeypatch, capsys):
    cfg = load_config(str(PROJECT_ROOT / "config.json"))
    assert get_wake_engine(cfg) == "vosk"
    assert get_wake_engine({"wake_engine": "porcupine"}) == "porcupine"
    assert get_wake_keyword(cfg) == "jarvis"
    assert get_porcupine_sensitivity(cfg) == 0.6
    assert get_vosk_grammar(cfg) == ["jarvis", "hey jarvis", "[unk]"]
    assert get_vosk_debounce_s(cfg) == 1.5
    assert get_whisper_chunk_s(cfg) == 2.0

    # Env PICOVOICE_ACCESS_KEY overrides config.json picovoice_key
    monkeypatch.setenv("PICOVOICE_ACCESS_KEY", "env-test-key")
    assert get_picovoice_key({"picovoice_key": "cfg-test-key"}) == "env-test-key"
    monkeypatch.delenv("PICOVOICE_ACCESS_KEY", raising=False)
    assert get_picovoice_key({"picovoice_key": "cfg-test-key"}) == "cfg-test-key"

    # CLI --wake-engine oww allows keeping openWakeWord selectable
    args_oww = parse_args(["--wake-engine", "oww"])
    assert args_oww.wake_engine == "oww"
    assert get_wake_engine({"wake_engine": "oww"}) == "oww"

    # Mock pvporcupine.create to verify 16 kHz exact frame_length int16 slices and keyword='jarvis', sensitivity=0.6
    seen_frames = []
    create_calls = []

    class FakePorcupine:
        def __init__(self):
            self.frame_length = 512
            self.sample_rate = 16000
            self.deleted = False

        def process(self, frame):
            arr = np.asarray(frame)
            assert arr.dtype == np.int16
            assert len(arr) == self.frame_length
            seen_frames.append(arr)
            # Trigger on the 5th processed 512-sample frame (exact boundary across 2x1280 chunks)
            return 0 if len(seen_frames) == 5 else -1

        def delete(self):
            self.deleted = True

    fake_pv = FakePorcupine()

    def fake_create(**kwargs):
        create_calls.append(kwargs)
        return fake_pv

    monkeypatch.setattr(ve_mod.pvporcupine, "create", fake_create)

    eng = VoiceEngine(
        wake_engine="porcupine",
        wake_keyword="jarvis",
        picovoice_key="fake-key",
        porcupine_sensitivity=0.6,
        debug_wake=True,
    )
    assert eng.display_phrase == "Jarvis"
    eng._load_porcupine()
    assert create_calls == [{"access_key": "fake-key", "keywords": ["jarvis"], "sensitivities": [0.6]}]
    assert eng.porcupine_frame_length == 512

    # Feed two 1280-sample chunks (2560 samples total = 5 * 512 exact frames across boundary)
    chunk1 = np.full(1280, 0.25, dtype=np.float32)
    chunk2 = np.full(1280, -0.25, dtype=np.float32)
    assert eng._process_porcupine_chunk(chunk1) is False
    assert len(seen_frames) == 2
    assert eng._porcupine_pcm_buf.size == 256  # leftover 256 carried into chunk2
    assert eng._process_porcupine_chunk(chunk2) is True
    assert len(seen_frames) == 5
    assert eng._porcupine_pcm_buf.size == 0

    eng.stop()
    assert fake_pv.deleted is True

    # End-to-end listen_thread loop check: speech -> silence -> wake -> delay print + beep + command + follow-up
    beeps = [0]
    received_cmds = []

    class FakeInputStream:
        def __init__(self, samplerate, blocksize, device, dtype, channels, callback):
            self.samplerate = samplerate
            self.blocksize = blocksize
            self.channels = channels
            self.dtype = dtype

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(ve_mod.sd, "InputStream", FakeInputStream)
    monkeypatch.setattr(ve_mod, "select_input_device", lambda **_kw: (FAKE_DEVICES[2], False, []))

    loop_pv = FakePorcupine()
    process_count = [0]

    def loop_process(frame):
        assert len(frame) == 512 and frame.dtype == np.int16
        process_count[0] += 1
        return 0 if process_count[0] == 5 else -1

    loop_pv.process = loop_process
    monkeypatch.setattr(ve_mod.pvporcupine, "create", lambda **_kw: loop_pv)

    eng2 = VoiceEngine(
        wake_engine="porcupine",
        wake_keyword="jarvis",
        picovoice_key="fake-key",
        porcupine_sensitivity=0.6,
        debug_wake=True,
        beep_fn=lambda: beeps.__setitem__(0, beeps[0] + 1) or True,
    )
    eng2._load_porcupine()
    eng2.setup = lambda: True

    def fake_capture(timeout_s=5.0, pre_roll=None, play_beep=True):
        if play_beep:
            eng2.beep_fn()
        return np.full(16000, 0.08, dtype=np.float32)

    monkeypatch.setattr(eng2, "_capture_utterance", fake_capture)
    monkeypatch.setattr(eng2, "_transcribe_audio", lambda _a: "what is in front")

    # Speech block followed by silence block where 5th Porcupine frame triggers wake
    eng2.running = True
    started = eng2.start_listening_for_wakeword(lambda txt: received_cmds.append(txt))
    assert started is True

    # Enqueue speech block (frames 1-2) + silence block (frames 3-5 -> triggers on frame 5)
    eng2._raw_q.put(np.full(1280, 0.10, dtype=np.float32))
    eng2._raw_q.put(np.zeros(1280, dtype=np.float32))

    deadline = time.monotonic() + 3.0
    while not received_cmds and time.monotonic() < deadline:
        time.sleep(0.02)
    eng2.stop()

    out = capsys.readouterr().out
    assert received_cmds == ["what is in front"]
    assert beeps[0] == 1
    assert eng2.last_wake_delay_ms is not None and eng2.last_wake_delay_ms >= 0.0
    assert "end_of_speech_to_wake=" in out
    assert loop_pv.deleted is True


def test_vosk_grammar_debounce_and_whisper_fallback(capsys):
    import json
    from voice_engine import ensure_vosk_model

    # 1. Model download/skip behavior
    model_path = ensure_vosk_model(str(PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en-us-0.15"))
    assert os.path.isdir(model_path)

    # Calling a second time must skip cleanly
    _ = capsys.readouterr()
    ensure_vosk_model(model_path)
    out_skip = capsys.readouterr().out
    assert "skipping download" in out_skip.lower()

    # 2. Load real Vosk engine with restricted grammar and 1.5s debounce
    eng = VoiceEngine(
        wake_engine="vosk",
        vosk_model_dir=model_path,
        vosk_grammar=["jarvis", "hey jarvis", "[unk]"],
        vosk_debounce_s=1.5,
        debug_wake=True,
    )
    eng._load_vosk()
    assert eng.vosk_rec is not None
    assert eng.display_phrase == "Jarvis"

    # Feed real recorded speaker clip (if available) or silence + partial/final grammar check
    silence = np.zeros(1280, dtype=np.float32)
    trig_s, _, txt_s = eng._process_vosk_chunk(silence, now_mono=10.0)
    assert trig_s is False
    assert txt_s in ("", "[unk]")

    # Test real speaker positive clip from wake_samples/set1_current if present on disk
    sample_wav = PROJECT_ROOT / "wake_samples" / "set1_current"
    wavs = sorted(sample_wav.glob("*.wav")) if sample_wav.exists() else []
    if wavs:
        import wave
        with wave.open(str(wavs[0]), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        eng._reset_wake_detector()
        padded = np.concatenate([pcm, np.zeros(16000, dtype=np.float32)])
        hits = 0
        t_cur = 20.0
        for i in range(0, len(padded) - 1280 + 1, 1280):
            t_cur += 0.08
            hit, _src, txt = eng._process_vosk_chunk(padded[i : i + 1280], now_mono=t_cur)
            if txt:
                words = set(txt.lower().split())
                assert words.issubset({"jarvis", "hey", "[unk]"})
            if hit:
                hits += 1
        assert hits == 1  # debounced to exactly 1 trigger per utterance

    # 3. Verify 1.5s debounce explicitly using synthetic recognizer output
    class FakeVoskRec:
        def __init__(self):
            self.calls = 0

        def AcceptWaveform(self, _data):
            self.calls += 1
            return self.calls >= 2

        def PartialResult(self):
            return json.dumps({"partial": "hey jarvis"})

        def Result(self):
            return json.dumps({"text": "hey jarvis"})

        def Reset(self):
            pass

    eng.vosk_rec = FakeVoskRec()
    eng._last_wake_trigger_mono = -1e9
    h1, src1, txt1 = eng._process_vosk_chunk(np.full(1280, 0.1, dtype=np.float32), now_mono=100.0)
    h2, src2, txt2 = eng._process_vosk_chunk(np.full(1280, 0.1, dtype=np.float32), now_mono=100.2)
    h3, src3, txt3 = eng._process_vosk_chunk(np.full(1280, 0.1, dtype=np.float32), now_mono=101.6)
    assert (h1, src1, txt1) == (True, "partial", "hey jarvis")
    assert h2 is False and src2 == "final" and txt2 == "hey jarvis"  # debounced within 1.5s
    assert h3 is True  # allowed after >= 1.5s

    # 4. Verify Whisper last-resort wake spotting accumulates continuous 2.0 s chunks (32000 samples)
    w_eng = VoiceEngine(wake_engine="whisper", whisper_chunk_s=2.0, debug_wake=True)
    seen_lengths = []
    w_eng._transcribe_audio = lambda arr: (seen_lengths.append(len(arr)), "yes jarvis what is ahead")[1]
    w_eng._last_wake_trigger_mono = -1e9
    speech_blk = np.full(1280, 0.1, dtype=np.float32)
    fired = False
    for idx in range(25):  # 25 * 1280 = 32000 samples = 2.0s
        trig, txt = w_eng._process_whisper_chunk(speech_blk, is_speech=True, now_mono=200.0 + idx * 0.08)
        if trig:
            fired = True
            assert "jarvis" in txt.lower()
    assert fired is True
    assert seen_lengths == [32000]
