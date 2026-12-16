"""Jetson profile: device detection, settings, TensorRT model choice, Gemini without google-genai,
and voice commands without Whisper (Vosk free speech)."""

import io
import json
import os
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")  # headless test machines have no sound card

import numpy as np  # noqa: E402

import config_manager  # noqa: E402
from config_manager import (  # noqa: E402
    DEFAULT_DEVICE_SETTINGS,
    detect_jetson,
    resolve_device_settings,
)


# ---------------------------------------------------------------------------
# Device detection and settings
# ---------------------------------------------------------------------------

def test_detect_jetson_from_device_tree_and_env(tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_DEVICE", raising=False)
    model = tmp_path / "model"
    model.write_bytes(b"NVIDIA Jetson Nano Developer Kit\x00")
    assert detect_jetson(model_paths=(str(model),), release_path=None)
    other = tmp_path / "other"
    other.write_bytes(b"Dell Inc. Inspiron\x00")
    assert not detect_jetson(model_paths=(str(other),), release_path=str(tmp_path / "missing"))
    monkeypatch.setenv("JARVIS_DEVICE", "jetson")
    assert detect_jetson(model_paths=(str(other),), release_path=None)
    monkeypatch.delenv("JARVIS_DEVICE")
    # Inside Docker /sys/firmware is hidden: detect from the GPU libraries/devices the nvidia runtime adds
    tegra = tmp_path / "tegra"
    tegra.mkdir()
    hidden = (str(tmp_path / "masked"),)
    assert detect_jetson(model_paths=hidden, release_path=None, marker_paths=(str(tegra),), machine="aarch64")
    assert not detect_jetson(model_paths=hidden, release_path=None, marker_paths=(str(tegra),), machine="x86_64")
    assert not detect_jetson(model_paths=hidden, release_path=None, marker_paths=(str(tmp_path / "none"),), machine="aarch64")
    monkeypatch.setenv("JARVIS_DEVICE", "jetson")
    monkeypatch.setenv("JARVIS_DEVICE", "laptop")
    assert not detect_jetson(model_paths=(str(model),), release_path=None)


def test_laptop_profile_keeps_old_behaviour():
    s = resolve_device_settings({"jetson": {"yolo_imgsz": 320}}, force_jetson=False)
    assert s == DEFAULT_DEVICE_SETTINGS
    assert s["yolo_imgsz"] == 416 and s["depth_every_n_frames"] == 2 and s["whisper_enabled"]
    assert not s["prefer_tensorrt"]


def test_jetson_profile_and_config_overrides():
    s = resolve_device_settings({}, force_jetson=True)
    assert s["name"] == "jetson" and s["prefer_tensorrt"] and not s["whisper_enabled"]
    assert s["depth_every_n_frames"] == 4
    s = resolve_device_settings(
        {"jetson": {"yolo_imgsz": "320", "depth_enabled": False, "depth_every_n_frames": "bad"}},
        force_jetson=True,
    )
    assert s["yolo_imgsz"] == 320 and s["depth_enabled"] is False and s["depth_every_n_frames"] == 4


def test_repo_config_has_jetson_section():
    cfg = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))
    s = resolve_device_settings(cfg, force_jetson=True)
    assert s["prefer_tensorrt"] and not s["whisper_enabled"]


# ---------------------------------------------------------------------------
# TensorRT engine selection and Gemini REST
# ---------------------------------------------------------------------------

def _assistant():
    import assistant

    return assistant


def test_load_yolo_prefers_engine_only_when_asked(tmp_path, monkeypatch):
    assistant = _assistant()
    calls = []
    monkeypatch.setattr(assistant, "YOLO", lambda path, **kw: calls.append((path, kw)) or path)
    pt = tmp_path / "yolov8n.pt"
    pt.write_bytes(b"x")
    assert assistant.load_yolo_model(str(pt), prefer_tensorrt=True) == str(pt)  # no engine yet
    engine = tmp_path / "yolov8n.engine"
    engine.write_bytes(b"x")
    assert assistant.load_yolo_model(str(pt), prefer_tensorrt=True) == str(engine)
    assert calls[-1][1] == {"task": "detect"}
    assert assistant.load_yolo_model(str(pt), prefer_tensorrt=False) == str(pt)  # laptop ignores engines


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_gemini_rest_request_and_answer(tmp_path):
    assistant = _assistant()
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8fakejpeg")
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["headers"] = {k.lower(): v for k, v in req.header_items()}
        seen["body"] = json.loads(req.data.decode("utf-8"))
        answer = {"candidates": [{"content": {"parts": [{"text": "A door is ahead."}, {"text": "It is open."}]}}]}
        return _FakeResp(json.dumps(answer).encode("utf-8"))

    text = assistant.gemini_rest_generate("KEY123", "what is ahead", str(img), "be brief", urlopen=fake_urlopen)
    assert text == "A door is ahead. It is open."
    assert seen["url"].endswith("/models/gemini-2.5-flash:generateContent")
    assert seen["headers"]["x-goog-api-key"] == "KEY123"
    assert "KEY123" not in seen["url"]  # key travels in a header, not the URL
    parts = seen["body"]["contents"][0]["parts"]
    assert parts[0]["text"] == "what is ahead"
    assert parts[1]["inline_data"]["mime_type"] == "image/jpeg"
    assert seen["body"]["system_instruction"]["parts"][0]["text"] == "be brief"


def test_ask_gemini_uses_rest_when_google_genai_missing(tmp_path, monkeypatch):
    assistant = _assistant()
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8")
    spoken = []
    monkeypatch.setitem(sys.modules, "google", None)  # makes 'from google import genai' fail
    monkeypatch.setattr(assistant, "get_gemini_api_key", lambda: "KEY")
    monkeypatch.setattr(assistant, "gemini_rest_generate", lambda *a, **k: "There is a chair. It is close!")
    monkeypatch.setattr(assistant, "_enqueue_tts", lambda text, **k: spoken.append(text))
    assistant.ask_gemini("what is in front of me", str(img))
    assert spoken == ["There is a chair.", "It is close!"]


# ---------------------------------------------------------------------------
# Voice without Whisper
# ---------------------------------------------------------------------------

class _FakeRec:
    def __init__(self, result):
        self.result = result
        self.fed = 0

    def Reset(self):
        pass

    def SetWords(self, _v):
        pass

    def AcceptWaveform(self, data):
        self.fed += len(data)
        return True

    def FinalResult(self):
        return json.dumps(self.result)


def test_questions_go_to_vosk_free_speech_when_whisper_is_off():
    from voice_engine import VoiceEngine

    ve = VoiceEngine(wake_engine="vosk", nav_only=False, use_whisper=False)
    assert ve.use_whisper is False and ve.model is None
    ve.vosk_cmd_rec = _FakeRec({"text": "[unk]"})  # grammar does not match a free question
    ve.vosk_free_rec = _FakeRec({
        "text": "what is in front of me",
        "result": [{"word": w, "conf": 0.9} for w in "what is in front of me".split()],
    })
    info = ve.transcribe_command_with_confidence(np.zeros(16000, dtype=np.float32))
    assert info["source"] == "vosk_free"
    assert info["text"] == "what is in front of me"
    assert ve.vosk_free_rec.fed > 0


def test_nav_only_still_never_uses_free_speech():
    from voice_engine import VoiceEngine

    ve = VoiceEngine(wake_engine="vosk", nav_only=True, use_whisper=False)
    ve.vosk_cmd_rec = _FakeRec({"text": "[unk]"})
    ve.vosk_free_rec = _FakeRec({"text": "random words"})
    info = ve.transcribe_command_with_confidence(np.zeros(16000, dtype=np.float32))
    assert info["text"] == "" and ve.vosk_free_rec.fed == 0


def test_free_recognizer_built_from_vosk_model(monkeypatch):
    import voice_engine

    fake_vosk = types.SimpleNamespace(
        Model=lambda path: ("model", path),
        KaldiRecognizer=lambda model, sr, *grammar: _FakeRec({"text": ""}),
    )
    monkeypatch.setattr(voice_engine, "vosk", fake_vosk)
    monkeypatch.setattr(voice_engine, "VOSK_AVAILABLE", True)
    monkeypatch.setattr(voice_engine, "ensure_vosk_model", lambda d: "/models/vosk-small")
    ve = voice_engine.VoiceEngine(wake_engine="vosk", use_whisper=False)
    assert ve._init_vosk_free_recognizer() is True
    assert ve.vosk_model == ("model", "/models/vosk-small")
    assert isinstance(ve.vosk_free_rec, _FakeRec)


def test_export_tool_engine_names():
    from tools.export_tensorrt import MODELS, engine_path_for

    assert engine_path_for("yolov8n.pt") == "yolov8n.engine"
    assert engine_path_for(MODELS[1]).endswith(os.path.join("weights", "best.engine"))


def test_no_speaker_prints_instead_of_crashing(tmp_path, monkeypatch, capsys):
    assistant = _assistant()
    monkeypatch.setattr(assistant.pygame.mixer, "get_init", lambda: None)
    loaded = []
    monkeypatch.setattr(assistant.pygame.mixer.music, "load", lambda p: loaded.append(p))
    assistant._play_pygame_audio_locked(str(tmp_path / "x.mp3"), "Person ahead.", None)
    assert "[Silent] Person ahead." in capsys.readouterr().out
    assert loaded == []


def test_offline_voice_cache_skips_generation(tmp_path, monkeypatch, capsys):
    assistant = _assistant()
    (tmp_path / "x").mkdir()
    cache = str(tmp_path / "x")
    monkeypatch.setattr(assistant, "tts_network_available", lambda *a, **k: False)

    def boom(*a, **k):
        raise AssertionError("must not try Edge-TTS while offline")

    monkeypatch.setattr(assistant.edge_tts, "Communicate", boom)
    cached, generated = assistant.pregenerate_tts_cache(["Turn left now.", "Person ahead."], cache_dir=cache)
    out = capsys.readouterr().out
    assert (cached, generated) == (0, 0)
    assert "no internet" in out and out.count("Failed") == 0


def test_tts_network_check_handles_unreachable_host():
    assistant = _assistant()
    assert assistant.tts_network_available(host="nonexistent.invalid", timeout=0.5) is False


def test_missing_adb_does_not_crash_startup(monkeypatch):
    assistant = _assistant()

    def no_adb():
        raise FileNotFoundError("Could not locate adb.exe")

    monkeypatch.setattr(assistant, "find_adb_path", no_adb)
    assert assistant.adb_path_or_default() == "adb"
    monkeypatch.setattr(assistant, "find_adb_path", lambda: "/usr/bin/adb")
    assert assistant.adb_path_or_default() == "/usr/bin/adb"


def test_jetson_starts_in_vision_mode_laptop_unchanged():
    import argparse

    assistant = _assistant()
    no_flag = argparse.Namespace(nav_only=None)
    jetson = resolve_device_settings({"nav_only": True}, force_jetson=True)
    laptop = resolve_device_settings({"nav_only": True}, force_jetson=False)
    assert assistant.resolve_nav_only(no_flag, {"nav_only": True}, device=jetson) is False
    assert assistant.resolve_nav_only(no_flag, {"nav_only": True}, device=laptop) is True
    assert assistant.resolve_nav_only(argparse.Namespace(nav_only=True), {}, device=jetson) is True
    override = resolve_device_settings({"jetson": {"nav_only": True}}, force_jetson=True)
    assert override["nav_only"] is True


def test_numpy_bool_alias_for_tensorrt():
    import types

    assistant = _assistant()
    assert hasattr(assistant.np, "bool")  # TensorRT 8.2 calls np.bool when loading .engine files
    # Same logic on a numpy 1.24-like module that lacks the alias (as in the Jetson container)
    fake_np = types.SimpleNamespace()
    src = (PROJECT_ROOT / "assistant.py").read_text(encoding="utf-8")
    shim = src[src.index('if not hasattr(np, "bool"):'):].split("\n\n", 1)[0]
    exec(shim, {"np": fake_np})
    assert fake_np.bool is bool
