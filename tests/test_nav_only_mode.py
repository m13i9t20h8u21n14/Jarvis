import json
import os
import sys
import tempfile
import time
import wave
from pathlib import Path
import numpy as np

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import assistant
import config_manager
from gps_receiver import LocationResult
from route_optimizer import RouteOptimizer
from turn_by_turn import TurnByTurnNavigator
from voice_engine import (
    VoiceEngine,
    build_nav_command_grammar,
    filter_voice_transcript,
)


def _make_fix(lat, lon, acc=5.0, age=0.5):
    return LocationResult(
        {
            "lat": lat,
            "lon": lon,
            "accuracy": acc,
            "bearing": 0.0,
            "speed": 1.2,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        age=age,
    )


def test_nav_only_config_and_cli_override():
    cfg = config_manager.load_config(str(PROJECT_ROOT / "config.json"))
    assert cfg.get("nav_only") is True
    assert config_manager.get_nav_only(cfg) is True
    assert config_manager.get_nav_only({"nav_only": False}) is False

    args_default = assistant.parse_args([])
    assert assistant.resolve_nav_only(args_default, cfg) is True

    args_no = assistant.parse_args(["--no-nav-only"])
    assert assistant.resolve_nav_only(args_no, cfg) is False

    args_yes = assistant.parse_args(["--nav-only"])
    assert assistant.resolve_nav_only(args_yes, {"nav_only": False}) is True


def test_command_grammar_and_vosk_load():
    dest_path = str(PROJECT_ROOT / "destinations.json")
    grammar, prompt = build_nav_command_grammar(dest_path)

    with open(dest_path, "r", encoding="utf-8") as f:
        destinations = json.load(f)["destinations"]

    assert len(destinations) == 14
    assert "[unk]" in grammar
    for cmd in ("where am i", "how far", "repeat", "stop navigation", "list places"):
        assert cmd in grammar

    # Main Gate and all destination names/aliases are represented in the grammar and Whisper prompt
    for entry in destinations:
        spoken = entry["spoken_name"].lower()
        assert f"take me to {spoken}" in grammar
        assert f"go to {spoken}" in grammar
        assert f"navigate to {spoken}" in grammar
        assert entry["spoken_name"] in prompt
        for alias in entry.get("aliases", []):
            assert f"take me to {alias.lower()}" in grammar

    assert "take me to main gate" in grammar
    assert "take me to gate" in grammar
    assert "take me to main entrance" in grammar

    # Verify Vosk command recognizer initializes cleanly on the bundled model
    # and that every vosk_alias token across destinations.json is 100% in-vocabulary
    model_dir = str(PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en-us-0.15")
    if os.path.isdir(model_dir):
        ve = VoiceEngine(
            wake_engine="vosk",
            vosk_model_dir=model_dir,
            command_grammar=grammar,
            whisper_initial_prompt=prompt,
            nav_only=True,
        )
        ve._load_vosk()
        assert ve.vosk_model is not None
        assert ve.vosk_cmd_rec is not None
        assert len(ve.active_vosk_command_grammar) > 10

        find_word = ve.vosk_model.vosk_model_find_word
        for entry in destinations:
            for alias in entry.get("vosk_aliases", []):
                missing = [tok for tok in alias.lower().split() if find_word(tok) < 0]
                assert not missing, (entry["spoken_name"], alias, missing)
                assert f"take me to {alias.lower()}" in ve.active_vosk_command_grammar


def test_every_destination_and_nav_commands_routed(tmp_path):
    dest_path = str(PROJECT_ROOT / "destinations.json")
    with open(dest_path, "r", encoding="utf-8") as f:
        destinations = json.load(f)["destinations"]

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=dest_path,
        log_path=str(tmp_path / "nav_log.csv"),
    )
    loc = _make_fix(13.3224522, 77.1466293)  # Main Gate inside campus

    # Every destination recognized without hitting Gemini
    for entry in destinations:
        spoken = entry["spoken_name"]
        for prefix in ("take me to", "go to", "navigate to"):
            target, msgs = assistant.route_user_command(
                f"{prefix} {spoken.lower()}",
                nav,
                loc=loc,
                calibration_active=False,
                nav_only=True,
            )
            assert target == "nav", (prefix, spoken, target, msgs)
            assert msgs and "Say take me to" not in msgs[0], (prefix, spoken, msgs)
            assert spoken.lower() in msgs[0].lower() or "arrived" in msgs[0].lower() or "near" in msgs[0].lower(), (
                prefix,
                spoken,
                msgs,
            )

    # Start an active route so "how far" reports remaining distance
    target, msgs = assistant.route_user_command("take me to dining hall", nav, loc=loc, nav_only=True)
    assert target == "nav" and nav.active

    target, msgs = assistant.route_user_command("how far", nav, loc=loc, nav_only=True)
    assert target == "nav" and any("step" in m.lower() and "dining hall" in m.lower() for m in msgs), msgs

    target, msgs = assistant.route_user_command("where am i", nav, loc=loc, nav_only=True)
    assert target == "nav" and any(("near" in m.lower() or "steps from" in m.lower()) and "main gate" in m.lower() for m in msgs), msgs

    target, msgs = assistant.route_user_command("list places", nav, loc=loc, nav_only=True)
    assert target == "nav" and any("Dining Hall" in m and "Main Gate" in m for m in msgs), msgs

    target, msgs = assistant.route_user_command("stop navigation", nav, loc=loc, nav_only=True)
    assert target == "nav" and not nav.active

    # "how far" when no route is active
    target, msgs = assistant.route_user_command("how far", nav, loc=loc, nav_only=True)
    assert target == "nav" and msgs == ["No active navigation."]


def test_nav_only_never_routes_to_gemini_and_rejects_unknown(tmp_path):
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
    )
    loc = _make_fix(13.3224522, 77.1466293)

    # Non-commands must NEVER return "gemini" when nav_only=True
    for phrase in (
        "what is the weather today",
        "tell me a joke",
        "who is the president",
        "hello jarvis how are you",
        "what is in front of me",
    ):
        target, msgs = assistant.route_user_command(phrase, nav, loc=loc, nav_only=True)
        assert target == "nav", (phrase, target, msgs)
        assert msgs == ["Say take me to, then a place name.", "Or say list places."], (phrase, msgs)

    # Unknown place after "take me to"
    target, msgs = assistant.route_user_command("take me to mars station", nav, loc=loc, nav_only=True)
    assert target == "nav"
    assert msgs == ["I don't know that place.", "Say list places to hear them."]


def test_nav_only_disables_followup_and_filters_short_noise():
    ve = VoiceEngine(nav_only=True)
    ve.open_followup_window(8.0)
    assert ve._followup_pending_after_tts == 0.0
    assert ve._followup_deadline == 0.0

    # Short noise / wake hallucinations filtered out
    for noise in ("Shh", "shh", "Jervis", "Cheers", "Jarvis", "hmm", "thank you for watching", "subscribe"):
        assert filter_voice_transcript(noise) == "", noise

    # Valid single-word disambiguations / control words preserved
    for valid in ("repeat", "done", "first", "second", "shivakumar", "atavi", "take me to main gate"):
        assert filter_voice_transcript(valid) != "", valid


def test_every_destination_reachable_via_vosk_alone(tmp_path):
    """Feed offline spoken WAV commands through Vosk alone (ve.model = None) and confirm all 14 destinations route."""
    model_dir = str(PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en-us-0.15")
    wav_dir = PROJECT_ROOT / "tests" / "fixtures" / "vosk_voice"
    assert os.path.isdir(model_dir), "Missing bundled Vosk model"
    assert wav_dir.is_dir(), "Missing offline Vosk voice WAV fixtures"

    dest_path = str(PROJECT_ROOT / "destinations.json")
    grammar, prompt = build_nav_command_grammar(dest_path)
    ve = VoiceEngine(
        wake_engine="vosk",
        vosk_model_dir=model_dir,
        command_grammar=grammar,
        whisper_initial_prompt=prompt,
        nav_only=True,
    )
    ve._load_vosk()
    ve.model = None  # Disable Whisper completely so only Vosk is exercised

    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=dest_path,
        log_path=str(tmp_path / "nav_log.csv"),
    )
    loc = _make_fix(13.3224522, 77.1466293)

    wav_expectations = [
        ("01_city_central_library.wav", "City Central Library"),
        ("02_dining_hall.wav", "Dining Hall"),
        ("03_shivakumar_gadduge.wav", "Shivakumar Swamiji Gadduge"),
        ("04_blind_school.wav", "Blind School"),
        ("05_atavi_gadduge.wav", "Shri Atavi Shivayogi Gadduge"),
        ("06_high_school.wav", "High School"),
        ("07_post_office.wav", "Post Office"),
        ("08_samudaya_bhavana.wav", "Samudaya Bhavana"),
        ("09_guest_house.wav", "Guest House"),
        ("10_kalyana_mantapa.wav", "Kalyana Mantapa"),
        ("11_exhibition_center.wav", "Exhibition Center"),
        ("12_rice_mill.wav", "Rice Mill"),
        ("13_kalyani.wav", "Kalyani"),
        ("14_main_gate.wav", "Main Gate"),
        ("15_kalyani_soundalike_1.wav", "Kalyani"),
        ("16_kalyani_soundalike_2.wav", "Kalyani"),
        ("17_gadduge_soundalike_1.wav", "Shivakumar Swamiji Gadduge"),
        ("18_gadduge_soundalike_2.wav", "Shri Atavi Shivayogi Gadduge"),
        ("19_kalyana_mantapa_soundalike.wav", "Kalyana Mantapa"),
        ("20_siddalingeshwara_high_school.wav", "High School"),
    ]

    for filename, expected_spoken in wav_expectations:
        with wave.open(str(wav_dir / filename), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        transcript = ve._transcribe_audio(pcm)
        assert transcript, f"Vosk failed to recognize {filename}"
        target, msgs = assistant.route_user_command(transcript, nav, loc=loc, nav_only=True)
        assert target == "nav", (filename, transcript, target, msgs)
        assert msgs and (
            expected_spoken.lower() in msgs[0].lower()
            or "arrived" in msgs[0].lower()
            or "near" in msgs[0].lower()
        ), (filename, transcript, expected_spoken, msgs)

    # Also verify Gadduge soundalike disambiguation -> Vosk in-vocab follow-up ("shiva kumar" / "at a vee")
    for bare in ("take me to good egg", "take me to gaddy gay"):
        t_amb, m_amb = assistant.route_user_command(bare, nav, loc=loc, nav_only=True)
        assert t_amb == "nav" and m_amb and m_amb[0].startswith("Did you mean "), (bare, m_amb)
        t_res, m_res = assistant.route_user_command("shiva kumar", nav, loc=loc, nav_only=True)
        assert t_res == "nav" and m_res and "Shivakumar Swamiji Gadduge" in m_res[0], (bare, m_res)
