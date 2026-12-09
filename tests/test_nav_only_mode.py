import json
import os
import sys
import tempfile
import time
from pathlib import Path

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
