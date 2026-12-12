import csv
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
    format_voice_failure_console,
    format_voice_failure_reply,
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
        unmatched_log_path=str(tmp_path / "unmatched_commands.csv"),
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
            if nav.pending_confirmation is not None:
                assert msgs == [f"Did you mean {spoken}? Say yes or no."], (prefix, spoken, msgs)
                target, msgs = assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
                assert target == "nav"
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
        unmatched_log_path=str(tmp_path / "unmatched_commands.csv"),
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
        unmatched_log_path=str(tmp_path / "unmatched_commands.csv"),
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
        ("21_en_dining_food_hall.wav", "Dining Hall"),
        ("22_en_dining.wav", "Dining Hall"),
        ("23_en_wedding_hall.wav", "Kalyana Mantapa"),
        ("24_en_function_hall.wav", "Kalyana Mantapa"),
        ("25_en_community_hall.wav", "Samudaya Bhavana"),
        ("26_en_guest_lodge.wav", "Guest House"),
        ("27_en_pond.wav", "Kalyani"),
        ("28_en_water_tank.wav", "Kalyani"),
    ]

    assert ve.vosk_yesno_rec is not None

    for filename, expected_spoken in wav_expectations:
        with wave.open(str(wav_dir / filename), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        tx = ve.transcribe_command_with_confidence(pcm)
        transcript = tx["text"]
        assert transcript, f"Vosk failed to recognize {filename}"
        assert tx["confidence"] is not None and 0.0 <= tx["confidence"] <= 1.0
        target, msgs = assistant.route_user_command(
            transcript,
            nav,
            loc=loc,
            nav_only=True,
            voice_confidence=tx["confidence"],
        )
        assert target == "nav", (filename, transcript, target, msgs)
        if nav.pending_confirmation is not None:
            assert msgs == [f"Did you mean {expected_spoken}? Say yes or no."], (filename, transcript, msgs)
            target, msgs = assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
            assert target == "nav"
        assert msgs and (
            expected_spoken.lower() in msgs[0].lower()
            or "arrived" in msgs[0].lower()
            or "near" in msgs[0].lower()
        ), (filename, transcript, expected_spoken, msgs)


def test_vosk_aliases_collision_free_and_no_somebody():
    """
    Verify 'somebody' is removed, restored plain-English aliases are present, and no
    vosk_aliases or restored aliases collide on DISTINCTIVE words (ignoring generic words).
    """
    with open(PROJECT_ROOT / "destinations.json", "r", encoding="utf-8") as f:
        destinations = json.load(f)["destinations"]

    generic_words = {
        "hall", "house", "school", "gate", "office", "centre", "center", "room",
        "the", "sri", "shri", "to", "a", "an", "for", "of", "and", "or", "in", "at", "main",
    }

    restored_expected = {
        "Dining Hall": {"food hall", "dining"},
        "Kalyana Mantapa": {"wedding hall", "function hall"},
        "Samudaya Bhavana": {"community hall"},
        "Guest House": {"guest lodge"},
        "Kalyani": {"pond", "water tank"},
    }
    by_name = {d["spoken_name"]: d for d in destinations}
    for place, expected_aliases in restored_expected.items():
        actual_aliases = set(by_name[place].get("aliases", []))
        assert expected_aliases.issubset(actual_aliases), (place, expected_aliases - actual_aliases)

    def _distinctive(phrase):
        return [w for w in phrase.lower().strip().split() if w not in generic_words]

    def _one_word_apart(w1, w2):
        if not w1 or not w2:
            return False
        if w1 == w2:
            return True
        if abs(len(w1) - len(w2)) > 1:
            return False
        if len(w1) == 1 and len(w2) == 1:
            return False
        if len(w1) == len(w2):
            return sum(a != b for a, b in zip(w1, w2)) == 1
        shorter, longer = (w1, w2) if len(w1) < len(w2) else (w2, w1)
        i = j = diffs = 0
        while i < len(shorter) and j < len(longer):
            if shorter[i] == longer[j]:
                i += 1
                j += 1
            else:
                diffs += 1
                if diffs > 1:
                    return False
                j += 1
        return True

    rows = []
    word_owners = {}
    restored_flat = {p for ps in restored_expected.values() for p in ps}
    for entry in destinations:
        name = entry["spoken_name"]
        if name == "Shivakumar Swamiji Gadduge":
            assert "somebody" not in entry.get("vosk_aliases", [])
        for kind in ("aliases", "vosk_aliases"):
            for ph in entry.get(kind, []):
                ph_l = ph.lower().strip()
                d_words = _distinctive(ph_l)
                is_checked = (kind == "vosk_aliases") or (ph_l in restored_flat)
                rows.append((name, kind, ph_l, d_words, is_checked))
                if is_checked:
                    for w in set(d_words):
                        word_owners.setdefault(w, set()).add(name)

    shared_words = {w: sorted(owners) for w, owners in word_owners.items() if len(owners) > 1}
    assert shared_words == {}, f"Shared distinctive words across destinations: {shared_words}"

    collisions = []
    for i in range(len(rows)):
        n1, _k1, p1, w1, c1 = rows[i]
        for j in range(i + 1, len(rows)):
            n2, _k2, p2, w2, c2 = rows[j]
            if n1 == n2 or (not c1 and not c2):
                continue
            if _one_word_apart(w1, w2):
                collisions.append((n1, p1, w1, n2, p2, w2))
    assert collisions == [], f"Distinctive word collisions across destinations: {collisions}"


def test_confidence_threshold_and_yes_no_confirmation_flow(tmp_path):
    """Exact match + conf >= 0.8 starts immediately; conf < 0.8 asks yes/no; no resets to ask again."""
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    unmatched_csv = str(tmp_path / "unmatched_commands.csv")
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=unmatched_csv,
    )
    loc = _make_fix(13.3224522, 77.1466293)

    # Low confidence (< 0.8) even on exact alias -> asks confirmation
    t1, m1 = assistant.route_user_command("take me to dining hall", nav, loc=loc, nav_only=True, voice_confidence=0.62)
    assert t1 == "nav" and m1 == ["Did you mean Dining Hall? Say yes or no."]
    assert not nav.active and nav.pending_confirmation is not None

    # Saying "no" cancels and prompts to repeat place name
    t_no, m_no = assistant.route_user_command("no", nav, loc=loc, nav_only=True, voice_confidence=0.95)
    assert t_no == "nav" and m_no == ["Say the place name again."]
    assert not nav.active and nav.pending_confirmation is None

    # Repeat low confidence -> "yes" starts route cleanly
    assistant.route_user_command("take me to dining hall", nav, loc=loc, nav_only=True, voice_confidence=0.70)
    t_yes, m_yes = assistant.route_user_command("yes", nav, loc=loc, nav_only=True, voice_confidence=0.95)
    assert t_yes == "nav" and m_yes[0].startswith("Dining Hall.") and nav.active
    nav.stop()

    # Exact match with high confidence (>= 0.8) starts immediately without confirmation
    t_hi, m_hi = assistant.route_user_command("take me to dining hall", nav, loc=loc, nav_only=True, voice_confidence=0.88)
    assert t_hi == "nav" and m_hi[0].startswith("Dining Hall.") and nav.active and nav.pending_confirmation is None


def test_kalyani_always_confirms_regardless_of_confidence(tmp_path):
    """Kalyani (water tank) must ALWAYS ask 'Did you mean Kalyani? Say yes or no.' at any confidence."""
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched_commands.csv"),
    )
    loc = _make_fix(13.3224522, 77.1466293)

    for conf in (1.0, 0.85, 0.50, None):
        nav.pending_confirmation = None
        nav.stop()
        t, msgs = assistant.route_user_command("take me to kalyani", nav, loc=loc, nav_only=True, voice_confidence=conf)
        assert t == "nav" and msgs == ["Did you mean Kalyani? Say yes or no."], (conf, msgs)
        assert not nav.active and nav.pending_confirmation is not None

    # Confirming yes starts Kalyani navigation
    t_ok, m_ok = assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
    assert t_ok == "nav" and m_ok[0].startswith("Kalyani.") and nav.active


def test_double_metaphone_rice_milk_and_unmatched_csv_log(tmp_path):
    """Fuzzy/Double Metaphone ('rice milk' / 'ryce meel') asks 'Did you mean Rice Mill?' and logs unmatched/rejected commands."""
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    unmatched_csv = tmp_path / "unmatched_commands.csv"
    nav = TurnByTurnNavigator(
        ro,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(unmatched_csv),
    )
    loc = _make_fix(13.3224522, 77.1466293)

    # 1. "rice milk" -> fuzzy match to Rice Mill -> asks confirmation
    t1, m1 = assistant.route_user_command("take me to rice milk", nav, loc=loc, nav_only=True, voice_confidence=0.90)
    assert t1 == "nav" and m1 == ["Did you mean Rice Mill? Say yes or no."]
    assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
    assert nav.active and nav.current_dest["spoken_name"] == "Rice Mill"
    nav.stop()

    # 2. Pure Double Metaphone phonetic match after fuzzy miss ("ryce meel" -> QRatio < 80, Metaphone RSML == RSML)
    t2, m2 = assistant.route_user_command("take me to ryce meel", nav, loc=loc, nav_only=True, voice_confidence=0.82)
    assert t2 == "nav" and m2 == ["Did you mean Rice Mill? Say yes or no."], m2
    t2_no, m2_no = assistant.route_user_command("no", nav, loc=loc, nav_only=True)
    assert t2_no == "nav" and m2_no == ["Say the place name again."]

    # 3. Unknown place & rejected non-command logged to unmatched_commands.csv
    assistant.route_user_command("take me to completely unknown planet", nav, loc=loc, nav_only=True, voice_confidence=0.55)
    assistant.route_user_command("what time is the train", nav, loc=loc, nav_only=True, voice_confidence=0.72)

    assert unmatched_csv.exists()
    with open(unmatched_csv, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["time", "heard text", "best guess", "confidence", "yes/no answer"]
    data_rows = rows[1:]
    assert any("rice milk" in r[1] and r[2] == "Rice Mill" and r[4] == "yes" for r in data_rows), data_rows
    assert any("ryce meel" in r[1] and r[2] == "Rice Mill" and r[4] == "no" for r in data_rows), data_rows
    assert any("completely unknown planet" in r[1] for r in data_rows), data_rows
    assert any("what time is the train" in r[1] for r in data_rows), data_rows


def test_vosk_rejects_multi_phrase_word_salad_and_whisper_filters():
    grammar, prompt = build_nav_command_grammar(str(PROJECT_ROOT / "destinations.json"))
    ve = VoiceEngine(
        wake_engine="vosk",
        command_grammar=grammar,
        whisper_initial_prompt=prompt,
        nav_only=True,
    )
    ve.active_vosk_command_grammar = [p for p in grammar]

    class StubVoskRec:
        def __init__(self, payloads):
            self._payloads = list(payloads)
            self._cur = {}

        def Reset(self):
            pass

        def AcceptWaveform(self, _data):
            return True

        def FinalResult(self):
            self._cur = self._payloads.pop(0) if self._payloads else {"text": ""}
            return json.dumps(self._cur)

    # Whisper spy should NOT be called when Vosk returns rejected words or [unk] in nav_only mode
    whisper_calls = []

    class FakeSeg:
        def __init__(self, text, no_speech_prob=0.1, avg_logprob=-0.2):
            self.text = text
            self.no_speech_prob = no_speech_prob
            self.avg_logprob = avg_logprob

    class SpyWhisper:
        def __init__(self, segs):
            self._segs = list(segs)

        def transcribe(self, _audio, **_kw):
            whisper_calls.append(True)
            return self._segs.pop(0), None

    ve.vosk_cmd_rec = StubVoskRec([
        {"text": "ba van", "result": [{"word": "ba", "conf": 0.9}, {"word": "van", "conf": 0.9}]},
        {"text": "have enough", "result": [{"word": "have", "conf": 0.9}, {"word": "enough", "conf": 0.9}]},
        {"text": "at a", "result": [{"word": "at", "conf": 0.9}, {"word": "a", "conf": 0.9}]},
        {"text": "kelly ani", "result": [{"word": "kelly", "conf": 0.9}, {"word": "ani", "conf": 0.9}]},
        {"text": "take me to dining hall take me to main gate", "result": []},
        {"text": "go jonah shala", "result": []},
        {"text": "[unk]", "result": []},
        {"text": "[unk] take me to dining hall [unk]", "result": [{"word": "dining", "conf": 0.95}, {"word": "hall", "conf": 0.95}]},
        {"text": ""},  # Vosk heard nothing at all -> Whisper allowed
        {"text": ""},  # Whisper no_speech_prob > 0.5 -> rejected
        {"text": ""},  # Whisper hallucination -> rejected
        {"text": ""},  # Valid Whisper command when Vosk heard nothing -> accepted
    ])
    ve.model = SpyWhisper([
        [FakeSeg("thank you very much", no_speech_prob=0.2)],
        [FakeSeg("take me to dining hall", no_speech_prob=0.75)],
        [FakeSeg("see you in the next video", no_speech_prob=0.1)],
        [FakeSeg("take me to post office", no_speech_prob=0.1)],
    ])

    audio = np.zeros(16000, dtype=np.float32)

    # First 7: multi-phrase / word-salad / [unk]-only must be rejected WITHOUT touching Whisper
    for bad_idx in range(7):
        res = ve.transcribe_command_with_confidence(audio)
        assert res["text"] == "", (bad_idx, res)
        assert res["source"] == "vosk_rejected", (bad_idx, res)
    assert len(whisper_calls) == 0

    # 8th: single valid phrase after stripping [unk] -> accepted
    res_ok = ve.transcribe_command_with_confidence(audio)
    assert res_ok["text"] == "take me to dining hall"
    assert res_ok["source"] == "vosk"
    assert abs(res_ok["confidence"] - 0.95) < 1e-6

    # 9th..10th in nav_only=True: even when Vosk hears nothing (""), Whisper MUST NEVER be called
    res_empty_nav = ve.transcribe_command_with_confidence(audio)
    assert res_empty_nav["text"] == ""
    assert res_empty_nav["source"] == "vosk_empty"
    assert len(whisper_calls) == 0

    # Switch nav_only=False -> Whisper hallucination & no_speech_prob filters still run
    ve.nav_only = False
    res_h1 = ve.transcribe_command_with_confidence(audio)
    assert res_h1["text"] == ""
    assert len(whisper_calls) == 1

    # no_speech_prob > 0.5 rejected
    res_ns = ve.transcribe_command_with_confidence(audio)
    assert res_ns["text"] == ""
    assert len(whisper_calls) == 2

    # "see you in the next video" rejected
    res_h2 = ve.transcribe_command_with_confidence(audio)
    assert res_h2["text"] == ""
    assert len(whisper_calls) == 3

    # Valid Whisper command with low no_speech_prob succeeds when nav_only=False
    res_w_ok = ve.transcribe_command_with_confidence(audio)
    assert res_w_ok["text"] == "take me to post office"
    assert res_w_ok["source"] == "whisper"
    assert len(whisper_calls) == 4


def test_vosk_near_match_bare_places_helpful_replies_and_no_gps(tmp_path):
    """
    Verify:
      - Clipped endings ('where am' -> 'where am i', 'how' -> 'how far') run directly.
      - Ambiguous near-match ('beacon' -> 'beacon on'/'beacon off') asks 'Did you mean ...? Say yes or no.'
      - Real nonsense is rejected; helpful replies suggest closest phrase and add list-places tip every 3rd failure.
      - Bare place names ('high school', 'kalyani') ask 'Take you to <Place>? Say yes or no.'
      - 'where am I' and 'how far' answer cleanly even without GPS.
    """
    grammar, prompt = build_nav_command_grammar(str(PROJECT_ROOT / "destinations.json"))
    assert "high school" in grammar and "kalyani" in grammar

    ve = VoiceEngine(
        wake_engine="vosk",
        command_grammar=grammar,
        whisper_initial_prompt=prompt,
        nav_only=True,
    )
    ve.active_vosk_command_grammar = [p for p in grammar]

    class StubVoskRec:
        def __init__(self, payloads):
            self._payloads = list(payloads)

        def Reset(self):
            pass

        def AcceptWaveform(self, _data):
            return True

        def FinalResult(self):
            return json.dumps(self._payloads.pop(0) if self._payloads else {"text": ""})

    ve.vosk_cmd_rec = StubVoskRec([
        {"text": "where am", "result": [{"word": "where", "conf": 0.9}, {"word": "am", "conf": 0.9}]},
        {"text": "how", "result": [{"word": "how", "conf": 0.9}]},
        {"text": "beacon", "result": [{"word": "beacon", "conf": 0.9}]},
        {"text": "where is", "result": [{"word": "where", "conf": 0.9}, {"word": "is", "conf": 0.9}]},
        {"text": "xyzzy blarg", "result": [{"word": "xyzzy", "conf": 0.8}, {"word": "blarg", "conf": 0.8}]},
    ])
    audio = np.zeros(16000, dtype=np.float32)

    # 1. Clipped "where am" and "how" run directly
    r1 = ve.transcribe_command_with_confidence(audio)
    assert r1["text"] == "where am i" and r1["needs_confirmation"] is False
    r2 = ve.transcribe_command_with_confidence(audio)
    assert r2["text"] == "how far" and r2["needs_confirmation"] is False

    # 2. Ambiguous near-match ("beacon" -> "beacon on" / "beacon off") -> triggers yes/no confirmation
    r3 = ve.transcribe_command_with_confidence(audio)
    assert r3["needs_confirmation"] is True and r3["source"] == "vosk_confirm"

    # 3. Moderate near-miss ("where is") -> rejected with helpful suggestion; pure nonsense -> rejected with no suggestion
    r4 = ve.transcribe_command_with_confidence(audio)
    assert r4["text"] == "" and r4["suggestion"] == "where am i"
    # Spoken reply never repeats the misheard words (no robotic fallback voice); console shows them.
    assert format_voice_failure_reply(r4["heard_text"], r4["suggestion"], 1) == "I didn't catch that."
    assert "where am i" in format_voice_failure_console(r4["heard_text"], r4["suggestion"])

    r5 = ve.transcribe_command_with_confidence(audio)
    assert r5["text"] == "" and not r5.get("suggestion")
    assert format_voice_failure_reply("", "", 2) == "I didn't catch that."
    assert (
        format_voice_failure_reply(r4["heard_text"], r4["suggestion"], 3)
        == "I didn't catch that. Say list places, or take me to, then a place."
    )

    # 4. Navigator routing checks
    ro = RouteOptimizer(osm_file=str(PROJECT_ROOT / "siddaganga.osm"))
    nav = TurnByTurnNavigator(
        ro,
        step_length=0.75,
        destinations_path=str(PROJECT_ROOT / "destinations.json"),
        log_path=str(tmp_path / "nav_log.csv"),
        unmatched_log_path=str(tmp_path / "unmatched_commands.csv"),
    )
    loc = _make_fix(13.3224522, 77.1466293)

    # Ambiguous near-match -> asks "Did you mean ...? Say yes or no." and confirms on "yes"
    t_amb, m_amb = assistant.route_user_command(
        r3["text"],
        nav,
        loc=loc,
        nav_only=True,
        voice_confidence=r3["confidence"],
        force_confirm=r3["needs_confirmation"],
        heard_text=r3["heard_text"],
    )
    assert t_amb == "nav" and m_amb == [f"Did you mean {r3['text']}? Say yes or no."]
    _ty, my = assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
    assert my[0].startswith("Audio beacon")

    # Bare "high school" -> "Take you to High School? Say yes or no." -> yes starts route
    t_hs, m_hs = assistant.route_user_command("high school", nav, loc=loc, nav_only=True, voice_confidence=0.95)
    assert t_hs == "nav" and m_hs == ["Take you to High School? Say yes or no."]
    assert not nav.active and nav.pending_confirmation is not None
    _t_hs_y, m_hs_y = assistant.route_user_command("yes", nav, loc=loc, nav_only=True)
    assert nav.active and nav.current_dest["spoken_name"] == "High School", m_hs_y
    nav.stop()

    # Bare "kalyani" always confirms regardless of confidence
    t_k, m_k = assistant.route_user_command("kalyani", nav, loc=loc, nav_only=True, voice_confidence=1.0)
    assert t_k == "nav" and m_k == ["Take you to Kalyani? Say yes or no."]
    nav.pending_confirmation = None

    # No GPS: "where am I" and "how far" always answer cleanly
    t_no_wai, m_no_wai = assistant.route_user_command("where am i", nav, loc=None, nav_only=True)
    t_no_hf, m_no_hf = assistant.route_user_command("how far", nav, loc=None, nav_only=True)
    assert t_no_wai == "nav" and m_no_wai == ["GPS not connected, I can't tell where you are yet."]
    assert t_no_hf == "nav" and m_no_hf == ["GPS not connected, I can't tell where you are yet."]
