"""
Generate and update the offline Voice-Command Cheat Sheet in phone/README.md
directly from destinations.json, build_nav_command_grammar, and tests/fixtures/vosk_voice/*.wav.
Prints the regenerated cheat sheet to stdout.
"""

import os
import sys
import wave
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(os.environ.get("TEMP", "/tmp"), "yolo_cfg"))

from turn_by_turn_core import load_destinations, match_destination_detailed
from voice_engine import VoiceEngine, build_nav_command_grammar


CHEAT_SHEET_HEADING = "## Voice-Command Cheat Sheet (Offline Navigation Mode)"


def collect_wav_verified_phrases(
    destinations_path=None,
    wav_dir=None,
    model_dir=None,
):
    """Run every WAV fixture through Vosk alone and group exact accepted phrases by destination."""
    dest_path = str(destinations_path or (PROJECT_ROOT / "destinations.json"))
    wav_root = Path(wav_dir or (PROJECT_ROOT / "tests" / "fixtures" / "vosk_voice"))
    vosk_dir = str(model_dir or (PROJECT_ROOT / "models" / "vosk" / "vosk-model-small-en-us-0.15"))

    dests = load_destinations(dest_path)
    grammar, prompt = build_nav_command_grammar(dest_path)
    ve = VoiceEngine(
        wake_engine="vosk",
        vosk_model_dir=vosk_dir,
        command_grammar=grammar,
        whisper_initial_prompt=prompt,
        nav_only=True,
    )
    ve._load_vosk()
    ve.model = None

    by_place = {d["spoken_name"]: [] for d in dests}
    for wpath in sorted(wav_root.glob("*.wav")):
        with wave.open(str(wpath), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        tx = ve.transcribe_command_with_confidence(pcm)
        phrase = str(tx.get("text") or "").strip()
        if not phrase:
            raise RuntimeError(f"WAV fixture rejected by Vosk: {wpath.name}")
        query = phrase
        for prefix in ("take me to ", "go to ", "navigate to "):
            if query.startswith(prefix):
                query = query[len(prefix):]
                break
        status, match, meta = match_destination_detailed(query, dests)
        if status != "match" or match is None:
            raise RuntimeError(f"WAV fixture {wpath.name} ({phrase!r}) resolved to status={status!r}")
        name = match["spoken_name"]
        conf = tx.get("confidence")
        existing = [item["phrase"] for item in by_place[name]]
        if phrase not in existing:
            by_place[name].append(
                {
                    "phrase": phrase,
                    "wav": wpath.name,
                    "confidence": conf,
                    "exact": bool(meta.get("exact", False)),
                }
            )
    return dests, by_place


def format_cheat_sheet(dests, by_place):
    """Render Markdown for the Voice-Command Cheat Sheet section."""
    lines = [
        CHEAT_SHEET_HEADING,
        "",
        'Say **`"Jarvis"`** (wait for the beep), then speak one of the verified phrases below (`"take me to <place>"`, `"go to <place>"`, or `"navigate to <place>"`).',
        "",
        "### Control & Confirmation Commands",
        "",
        "| Say | What Jarvis Does |",
        "|---|---|",
        "| **`where am i`** | Announces your nearest landmark and distance in steps. |",
        "| **`how far`** | Announces remaining steps to the active destination. |",
        "| **`repeat`** | Repeats the last spoken navigation cue. |",
        "| **`stop navigation`** | Cancels the current route. |",
        "| **`list places`** | Reads out all 14 campus destinations. |",
        "| **`yes`** / **`no`** | Replies to `\"Did you mean <place>? Say yes or no.\"` (`no` prompts you to say the place name again; **Kalyani** always asks to confirm). |",
        "",
        "### Verified Phrases Per Destination (WAV-Tested Against Current Vosk Grammar)",
        "",
        "| Destination | Exact Phrases Passing WAV Test Now |",
        "|---|---|",
    ]

    for d in dests:
        name = d["spoken_name"]
        note = " *(always confirms yes/no)*" if d.get("is_water") else ""
        items = by_place.get(name, [])
        if items:
            phrase_str = ", ".join(f"`{it['phrase']}`" for it in items)
        else:
            phrase_str = f"`take me to {name.lower()}`"
        lines.append(f"| **{name}**{note} | {phrase_str} |")

    lines.append("")
    return "\n".join(lines)


def update_phone_readme(readme_path=None):
    """Update phone/README.md with the regenerated cheat sheet and print it to stdout."""
    target = Path(readme_path or (PROJECT_ROOT / "phone" / "README.md"))
    dests, by_place = collect_wav_verified_phrases()
    cheat_md = format_cheat_sheet(dests, by_place)

    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    idx = existing.find(CHEAT_SHEET_HEADING)
    if idx >= 0:
        updated = existing[:idx].rstrip() + "\n\n" + cheat_md
    else:
        updated = (existing.rstrip() + "\n\n---\n\n" + cheat_md) if existing.strip() else cheat_md
    target.write_text(updated, encoding="utf-8")
    print(cheat_md)
    return updated


if __name__ == "__main__":
    update_phone_readme()
