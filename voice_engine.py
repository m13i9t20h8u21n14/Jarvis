import difflib
import inspect
import json
import math
import os
import queue
import re
import shutil
import threading
import time
import urllib.request
import wave
import zipfile
from collections import deque
from pathlib import Path
import numpy as np

try:
    import sounddevice as sd
    SD_AVAILABLE = True
except ImportError:
    sd = None
    SD_AVAILABLE = False
    print("Warning: sounddevice not installed. Voice features will be disabled.")

try:
    import vosk
    vosk.SetLogLevel(-1)
    VOSK_AVAILABLE = True
except ImportError:
    vosk = None
    VOSK_AVAILABLE = False

try:
    import pvporcupine
    PV_AVAILABLE = True
except ImportError:
    pvporcupine = None
    PV_AVAILABLE = False

try:
    import openwakeword
    from openwakeword.model import Model as OpenWakeWordModel
    import openwakeword.utils
    OWW_AVAILABLE = True
except ImportError:
    openwakeword = None
    OpenWakeWordModel = None
    OWW_AVAILABLE = False

try:
    import pygame
except ImportError:
    pygame = None


KNOWN_OWW_MODELS = {
    "hey_jarvis": "Hey Jarvis",
    "alexa": "Alexa",
    "hey_mycroft": "Hey Mycroft",
    "hey_rhasspy": "Hey Rhasspy",
    "timer": "Timer",
    "weather": "Weather",
}

VOSK_MODEL_NAME = "vosk-model-small-en-us-0.15"
VOSK_MODEL_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL_NAME}.zip"
DEFAULT_VOSK_GRAMMAR = ["jarvis", "hey jarvis", "[unk]"]
DEFAULT_YESNO_GRAMMAR = ["yes", "yeah", "yep", "no", "nope", "[unk]"]
YESNO_CANONICAL = {"yes": "yes", "yeah": "yes", "yep": "yes", "no": "no", "nope": "no"}

ALLOWED_SINGLE_WORD_COMMANDS = {"repeat", "done", "first", "second", "shivakumar", "atavi"}
IGNORED_SHORT_TRANSCRIPTS = {
    "shh",
    "sh",
    "jervis",
    "jarvis",
    "hey jarvis",
    "cheers",
    "thanks",
    "thank you",
    "thank you very much",
    "thanks very much",
    "thank you so much",
    "thank you for watching",
    "thanks for watching",
    "thank you for listening",
    "thanks for listening",
    "see you in the next video",
    "see you next time",
    "see you later",
    "subscribe",
    "please subscribe",
    "like and subscribe",
    "dont forget to subscribe",
    "bye",
    "bye bye",
    "goodbye",
    "okay",
    "ok",
    "yes",
    "no",
    "uh",
    "um",
    "hmm",
    "you",
    "the",
    "so",
    "at a",
    "ba van",
    "have enough",
}
WHISPER_HALLUCINATION_SUBSTRINGS = (
    "thank you very much",
    "thanks very much",
    "thank you so much",
    "thank you for watching",
    "thanks for watching",
    "thank you for listening",
    "thanks for listening",
    "see you in the next video",
    "see you next time",
    "like and subscribe",
    "dont forget to subscribe",
    "please subscribe",
)


def _clean_grammar_phrase(text):
    words = re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower()).split()
    return " ".join(words)


def is_whisper_hallucination(text):
    """Return True if transcript matches known Whisper silence hallucinations or filler."""
    norm = _clean_grammar_phrase(text)
    if not norm:
        return True
    if norm in IGNORED_SHORT_TRANSCRIPTS:
        return True
    for sub in WHISPER_HALLUCINATION_SUBSTRINGS:
        if sub in norm:
            return True
    return False


VISION_COMMANDS = (
    "what is in front of me",
    "what is in front",
    "what do you see",
    "describe",
    "describe what you see",
    "describe the scene",
    "read this",
    "read the text",
    "is the path clear",
    "is anyone in front of me",
    "how many people",
    "what color is this",
    "what is this",
)


def build_nav_command_grammar(destinations_path="destinations.json", campus_name="Siddaganga Mutt", include_vision=False):
    """
    Build (command_grammar_list, whisper_initial_prompt) from destinations JSON for
    Vosk fixed-grammar command recognition + campus-biased Whisper prompt.
    include_vision adds camera questions ("what is in front of me", "describe") for vision mode
    when Whisper is off (Jetson), so Vosk recognises them instead of guessing free speech.
    """
    base_cmds = [
        "where am i",
        "how far",
        "repeat",
        "stop navigation",
        "list places",
        "beacon on",
        "beacon off",
        "callouts on",
        "callouts off",
        "calibrate steps",
        "done",
        "first",
        "second",
        "shivakumar",
        "atavi",
    ]
    phrases = list(base_cmds)
    if include_vision:
        phrases.extend(VISION_COMMANDS)
    prompt_names = []

    resolved_path = destinations_path
    if (not resolved_path or not os.path.exists(resolved_path)) and destinations_path:
        cand = Path(__file__).resolve().parent / destinations_path
        if cand.exists():
            resolved_path = str(cand)

    if resolved_path and os.path.exists(resolved_path):
        try:
            with open(resolved_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            entries = data.get("destinations", []) if isinstance(data, dict) else data
            place_terms = []
            seen_terms = set()
            for entry in entries:
                spoken = str(entry.get("spoken_name") or entry.get("osm_name") or "").strip()
                if spoken and spoken not in prompt_names:
                    prompt_names.append(spoken)
                raw_terms = (
                    [spoken, entry.get("osm_name", "")]
                    + list(entry.get("aliases", []))
                    + list(entry.get("vosk_aliases", []))
                )
                for raw in raw_terms:
                    cleaned = _clean_grammar_phrase(raw)
                    if cleaned and cleaned not in seen_terms:
                        seen_terms.add(cleaned)
                        place_terms.append(cleaned)
            for place in place_terms:
                for prefix in ("take me to", "go to", "navigate to"):
                    phrases.append(f"{prefix} {place}")
                p_words = place.split()
                if len(p_words) >= 2 or (
                    len(place) >= 4
                    and place not in YESNO_CANONICAL
                    and place not in ("hall", "house", "school", "gate", "office", "centre", "center", "room")
                ):
                    phrases.append(place)
        except Exception as exc:
            print(f"[Voice] Failed loading command grammar destinations ({exc}); using base commands.")

    deduped = []
    seen = set()
    for p in phrases:
        if p and p not in seen:
            seen.add(p)
            deduped.append(p)
    if "[unk]" not in seen:
        deduped.append("[unk]")

    prompt_places = ", ".join(prompt_names) if prompt_names else "Main Gate, Library"
    c_name = str(campus_name or "Siddaganga Mutt").strip()
    initial_prompt = (
        f"{c_name} campus navigation commands: "
        f"take me to {prompt_places}; where am I, how far, repeat, stop navigation, list places."
    )
    return deduped, initial_prompt


_GENERIC_NAV_PREFIXES = frozenset({
    "take",
    "take me",
    "take me to",
    "go",
    "go to",
    "navigate",
    "navigate to",
})


def _format_spoken_phrase(phrase):
    """Normalize display capitalization of recognized grammar tokens (e.g. 'where am i' -> 'where am I')."""
    tokens = str(phrase or "").strip().split()
    return " ".join("I" if t.lower() == "i" else t for t in tokens)


def format_voice_failure_reply(heard_text="", suggestion="", failure_count=1):
    """
    Build the SPOKEN failure reply using only pre-recorded (cached) phrases, so the robotic
    fallback voice never speaks a misheard word:
      - 'I didn't catch that.'
      - On every 3rd consecutive failure: append 'Say list places, or take me to, then a place.'
    What was heard and the closest command are printed to the console instead
    (see format_voice_failure_console).
    """
    base = "I didn't catch that."
    if int(failure_count or 0) >= 3 and (int(failure_count) % 3) == 0:
        return f"{base} Say list places, or take me to, then a place."
    return base


def format_voice_failure_console(heard_text="", suggestion=""):
    """Console-only hint: what Vosk heard and the closest valid command (never spoken)."""
    heard_clean = _clean_grammar_phrase(heard_text)
    sug_clean = _clean_grammar_phrase(suggestion)
    if heard_clean and sug_clean:
        return f"[Voice] Heard '{heard_clean}' - closest command: '{sug_clean}'"
    if heard_clean:
        return f"[Voice] Heard '{heard_clean}' - no matching command"
    return "[Voice] Nothing recognisable heard"


def match_vosk_grammar_candidate(stripped_text, valid_phrases):
    """
    Compare a cleaned Vosk hypothesis against grammar phrases using exact match,
    word-prefix matching, and word-level + character similarity.

    Returns (status, best_phrase, close_phrases, best_score):
      - 'exact': exact grammar phrase match
      - 'direct': >= 0.80 similarity with a single clearly best match (e.g. clipped 'where am' -> 'where am i')
      - 'confirm': 2+ close phrases >= 0.75 (ambiguous near-match -> 'Did you mean <phrase>? Say yes or no.')
      - 'suggest': best guess in [0.45, 0.75) (not executed; closest command printed to the console)
      - 'none': nonsense / multi-phrase word salad
    """
    q = _clean_grammar_phrase(stripped_text)
    phrases = [
        _clean_grammar_phrase(p)
        for p in (valid_phrases or [])
        if p and str(p).strip().lower() not in ("[unk]", "<unk>")
    ]
    phrases = list(dict.fromkeys(p for p in phrases if p))
    if not q or not phrases:
        return "none", None, [], 0.0

    phrase_set = set(phrases)
    if q in phrase_set:
        return "exact", q, [q], 1.0

    q_words = q.split()
    # Reject chained multi-phrase commands and short 2-word filler gibberish ('at a', etc.)
    if len(re.findall(r"\b(take me to|go to|navigate to)\b", q)) >= 2:
        return "none", None, [], 0.0
    if len(q) <= 4 and len(q_words) >= 2:
        return "none", None, [], 0.0
    if len(q_words) >= 7 and not q.startswith(("take me to ", "go to ", "navigate to ")):
        return "none", None, [], 0.0

    prefix_counts = {}
    for p in phrases:
        pw = p.split()
        for k in range(1, len(pw) + 1):
            pref = tuple(pw[:k])
            prefix_counts[pref] = prefix_counts.get(pref, 0) + 1

    scored = []
    for p in phrases:
        pw = p.split()
        score = 0.0

        # Exact word-prefix (clipped endings such as "where am" -> "where am i", "how" -> "how far")
        if len(q_words) < len(pw) and pw[: len(q_words)] == q_words:
            q_key = tuple(q_words)
            cnt = prefix_counts.get(q_key, 0)
            if q in _GENERIC_NAV_PREFIXES:
                score = 0.48
            elif len(q_words) >= 2:
                score = max(0.85, min(0.96, len(q_words) / float(len(pw)) + 0.18))
            elif len(q_words[0]) >= 3 and 1 <= cnt <= 4:
                score = 0.85

        # Word-level + full sequence similarity fallback
        if score == 0.0:
            best_w = 0.0
            for qw in q_words:
                w_max = 0.0
                for cw in pw:
                    if len(qw) >= 3 and cw.startswith(qw):
                        w_sc = max(0.80, len(qw) / float(max(1, len(cw))))
                    else:
                        w_sc = difflib.SequenceMatcher(None, qw, cw).ratio()
                    if w_sc > w_max:
                        w_max = w_sc
                best_w += w_max
            word_sim = best_w / float(max(len(q_words), len(pw)))
            seq_sim = difflib.SequenceMatcher(None, q, p).ratio()
            score = 0.5 * word_sim + 0.5 * seq_sim

        scored.append((score, p))

    scored.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    best_score, best_p = scored[0]

    # When multiple phrases share the same top tier (within 0.06 and >= 0.75), disambiguate cleanly.
    close = [p for sc, p in scored if sc >= 0.75]
    if len(close) >= 2:
        # Collapse identical destination meaning when prefixed query matches only 'take me to X' vs bare 'X'
        close_no_bare_dup = []
        close_set = set(close)
        for p in close:
            stripped_pref = re.sub(r"^(take me to|go to|navigate to)\s+", "", p)
            if p != stripped_pref and stripped_pref in close_set and not q.startswith(("take ", "go ", "navigate ")):
                continue
            close_no_bare_dup.append(p)
        if len(close_no_bare_dup) >= 2:
            top_pair = [p for sc, p in scored if sc >= max(0.75, best_score - 0.06)]
            if len(top_pair) >= 2:
                return "confirm", best_p, close_no_bare_dup, best_score

    if best_score >= 0.80:
        return "direct", best_p, [best_p], best_score
    if best_score >= 0.45:
        return "suggest", best_p, [best_p], best_score
    return "none", None, [], best_score


def filter_voice_transcript(text, allow_yesno=False):
    """
    Reject single-word noise / wake bleed / Whisper hallucinations ('Shh', 'Jervis', 'Cheers', etc.)
    while preserving valid short navigation commands ('repeat', 'done', 'first', 'second')
    and (when allow_yesno=True) yes/no confirmation replies.
    """
    cleaned = " ".join(str(text or "").strip().split())
    if not cleaned:
        return ""
    norm = _clean_grammar_phrase(cleaned)
    if not norm:
        return ""
    if allow_yesno and norm in YESNO_CANONICAL:
        return YESNO_CANONICAL[norm]
    if is_whisper_hallucination(cleaned):
        return ""
    words = norm.split()
    if len(words) < 2 and norm not in ALLOWED_SINGLE_WORD_COMMANDS:
        return ""
    return cleaned


def _is_valid_vosk_model_dir(model_path):
    p = Path(model_path)
    return p.is_dir() and (p / "conf").is_dir() and (p / "am" / "final.mdl").is_file()


def ensure_vosk_model(model_dir="models/vosk/vosk-model-small-en-us-0.15", url=VOSK_MODEL_URL):
    """
    Download and extract vosk-model-small-en-us-0.15 into models/vosk/ if missing.
    Prints the download size and skips cleanly when already present.
    """
    target = Path(model_dir)
    if not target.is_absolute() and not target.exists():
        repo_rel = Path(__file__).resolve().parent / target
        if repo_rel.exists():
            target = repo_rel
        else:
            target = Path(__file__).resolve().parent / target

    if _is_valid_vosk_model_dir(target):
        print(f"[Voice] Vosk model already present at '{target}'; skipping download.")
        return str(target)

    parent_dir = target.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    zip_tmp = parent_dir / f"{target.name}.zip.part"

    print(f"[Voice] Downloading Vosk model from {url} -> '{parent_dir}'...")
    req = urllib.request.Request(url, headers={"User-Agent": "JarvisVoice/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total_header = resp.headers.get("Content-Length")
        if total_header:
            print(f"[Voice] Download size: {int(total_header) / (1024 * 1024):.1f} MB ({total_header} bytes)")
        downloaded = 0
        with open(zip_tmp, "wb") as out_f:
            while True:
                buf = resp.read(1024 * 256)
                if not buf:
                    break
                out_f.write(buf)
                downloaded += len(buf)
    if not total_header:
        print(f"[Voice] Downloaded size: {downloaded / (1024 * 1024):.1f} MB ({downloaded} bytes)")

    with zipfile.ZipFile(zip_tmp, "r") as zf:
        zf.extractall(parent_dir)
    try:
        zip_tmp.unlink()
    except OSError:
        pass

    extracted_default = parent_dir / VOSK_MODEL_NAME
    if not _is_valid_vosk_model_dir(target) and _is_valid_vosk_model_dir(extracted_default):
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        extracted_default.replace(target)

    if not _is_valid_vosk_model_dir(target):
        raise RuntimeError(f"Vosk model extraction did not produce a valid model at '{target}'")

    print(f"[Voice] Vosk model ready at '{target}'.")
    return str(target)


def resolve_wake_phrase(wake_phrase):
    """Normalize a configured wake phrase into (model_arg, model_key, display_phrase)."""
    raw = str(wake_phrase or "hey_jarvis").strip()
    if raw.lower().endswith((".onnx", ".tflite")) or os.path.sep in raw or "/" in raw:
        stem = Path(raw).stem
        clean_stem = re.sub(r"_v\d+(?:\.\d+)*$", "", stem)
        display = clean_stem.replace("_", " ").strip().title() or raw
        return raw, stem, display

    normalized = re.sub(r"[\s-]+", "_", raw.lower()).strip("_")
    display = KNOWN_OWW_MODELS.get(normalized, normalized.replace("_", " ").title())
    return normalized, normalized, display


def list_input_devices():
    """Return metadata dicts for all audio input devices."""
    if not SD_AVAILABLE or sd is None:
        return []
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    inputs = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) > 0:
            ha_idx = int(dev.get("hostapi", 0))
            ha_name = hostapis[ha_idx]["name"] if 0 <= ha_idx < len(hostapis) else str(ha_idx)
            inputs.append({
                "index": idx,
                "name": str(dev.get("name", f"Device {idx}")),
                "hostapi": ha_name,
                "max_input_channels": int(dev.get("max_input_channels", 1)),
                "default_samplerate": float(dev.get("default_samplerate", 16000.0)),
            })
    return inputs


# ---------------------------------------------------------------------------
# Phone microphone over Wi-Fi (IP Webcam /audio.wav) - for boards with no mic (Jetson Nano)
# ---------------------------------------------------------------------------

def is_url_microphone(mic):
    """True when the microphone setting is a network audio stream URL."""
    return isinstance(mic, str) and mic.strip().lower().startswith(("http://", "https://"))


def _read_exact(read_fn, n):
    buf = b""
    while len(buf) < n:
        part = read_fn(n - len(buf))
        if not part:
            raise EOFError("audio stream ended while reading the WAV header")
        buf += part
    return buf


def parse_wav_stream_header(read_fn):
    """
    Read a (streaming) WAV header from read_fn and stop right at the PCM data.
    Returns (samplerate, channels, bits_per_sample).
    """
    riff = _read_exact(read_fn, 12)
    if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
        raise ValueError("phone audio is not a WAV stream (enable audio in IP Webcam)")
    fmt = None
    for _ in range(32):
        head = _read_exact(read_fn, 8)
        chunk_id, size = head[:4], int.from_bytes(head[4:8], "little")
        if chunk_id == b"fmt ":
            body = _read_exact(read_fn, size)
            audio_format = int.from_bytes(body[0:2], "little")
            channels = int.from_bytes(body[2:4], "little")
            samplerate = int.from_bytes(body[4:8], "little")
            bits = int.from_bytes(body[14:16], "little")
            if audio_format not in (1, 0xFFFE):
                raise ValueError(f"phone audio format {audio_format} is not PCM")
            fmt = (samplerate, channels, bits)
            if size % 2:
                _read_exact(read_fn, 1)
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError("WAV stream has no format chunk")
            return fmt
        else:
            _read_exact(read_fn, size + (size % 2))
    raise ValueError("WAV stream header too long")


class LinearResampler:
    """Streaming linear-interpolation resampler (float32 mono), good enough for speech."""

    def __init__(self, src_rate, dst_rate):
        self.src_rate = float(src_rate)
        self.dst_rate = float(dst_rate)
        self.step = self.src_rate / self.dst_rate
        self._buf = np.empty(0, dtype=np.float32)
        self._t = 0.0

    def process(self, samples):
        samples = np.asarray(samples, dtype=np.float32)
        if self.src_rate == self.dst_rate:
            return samples
        buf = np.concatenate((self._buf, samples)) if self._buf.size else samples
        if buf.size < 2:
            self._buf = buf
            return np.empty(0, dtype=np.float32)
        last = buf.size - 1
        if self._t > last:
            self._buf = buf
            return np.empty(0, dtype=np.float32)
        n = int(math.floor((last - self._t) / self.step)) + 1
        positions = self._t + np.arange(n) * self.step
        out = np.interp(positions, np.arange(buf.size), buf).astype(np.float32)
        self._t += n * self.step
        keep_from = min(int(math.floor(self._t)), last)
        self._buf = buf[keep_from:]
        self._t -= keep_from
        return out


class HttpWavInputStream:
    """
    Minimal stand-in for sounddevice.InputStream that reads a phone's microphone over HTTP
    (IP Webcam: http://PHONE:8080/audio.wav). Calls callback(indata[N,1], N, None, None) with
    float32 mono audio at `samplerate`. If the stream breaks, `failed` holds the error.
    """

    def __init__(self, url, samplerate, blocksize, callback, timeout=5.0, urlopen=None, read_size=2048):
        self.url = url
        self.samplerate = float(samplerate)
        self.blocksize = int(blocksize)
        self.channels = 1
        self.dtype = "float32"
        self.failed = None
        self.source_samplerate = None
        self._callback = callback
        self._timeout = float(timeout)
        self._urlopen = urlopen or urllib.request.urlopen
        self._read_size = int(read_size)
        self._stop = threading.Event()
        self._resp = None
        self._thread = None

    def __enter__(self):
        self._resp = self._urlopen(self.url, timeout=self._timeout)
        sr, ch, bits = parse_wav_stream_header(self._resp.read)
        if bits != 16:
            raise ValueError(f"phone audio has {bits}-bit samples; expected 16-bit PCM")
        self.source_samplerate = sr
        self._source_channels = max(1, ch)
        self._resampler = LinearResampler(sr, self.samplerate)
        print(f"[Voice] Phone microphone connected: {self.url} ({sr} Hz, {ch} ch -> {self.samplerate:.0f} Hz)")
        self._thread = threading.Thread(target=self._run, name="phone-mic", daemon=True)
        self._thread.start()
        return self

    def _run(self):
        frame_bytes = 2 * self._source_channels
        leftover = b""
        try:
            while not self._stop.is_set():
                data = self._resp.read(self._read_size)
                if not data:
                    raise EOFError("phone audio stream ended")
                data = leftover + data
                usable = len(data) - (len(data) % frame_bytes)
                leftover = data[usable:]
                if usable == 0:
                    continue
                pcm = np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0
                if self._source_channels > 1:
                    pcm = pcm.reshape(-1, self._source_channels).mean(axis=1)
                out = self._resampler.process(pcm)
                if out.size:
                    self._callback(out.reshape(-1, 1), int(out.size), None, None)
        except Exception as exc:
            if not self._stop.is_set():
                self.failed = exc

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        try:
            if self._resp is not None:
                self._resp.close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        return False


def can_open_input_device(device_index, samplerate=16000, blocksize=1280, channels=1, dtype="float32"):
    """Probe whether an input device index opens cleanly with the target stream settings."""
    if not SD_AVAILABLE or sd is None:
        return False, "sounddevice not installed"
    try:
        with sd.InputStream(
            samplerate=samplerate,
            blocksize=blocksize,
            device=device_index,
            dtype=dtype,
            channels=channels,
        ):
            return True, None
    except Exception as exc:
        return False, str(exc)


HEADSET_MIC_KEYWORDS = (
    "headset",
    "hands-free",
    "handsfree",
    "headphone",
    "earphone",
    "earbud",
    "airpods",
    "buds",
    "bluetooth",
    "bt ",
    "usb audio",
    "usb mic",
    "jbl",
    "sony",
    "bose",
    "boat",
    "oneplus",
    "realme",
    "nothing",
)
VIRTUAL_NOISE_DEVICES = ("stereo mix", "wave out", "what u hear")


def is_headset_device(device_info):
    """Return True if input device looks like a connected headset / Bluetooth / USB headset mic."""
    name = str((device_info or {}).get("name") or "").lower()
    if not name or any(bad in name for bad in VIRTUAL_NOISE_DEVICES):
        return False
    return any(kw in name for kw in HEADSET_MIC_KEYWORDS)


def select_input_device(
    preferred=None,
    samplerate=16000,
    blocksize=1280,
    input_devices=None,
    open_check_fn=None,
    default_input_index=None,
    verbose=True,
):
    """
    Pick an audio input device matching preferred (index or name substring).
    When preferred is None, '', or 'auto', defaults to a connected headset microphone
    first, then the system default or remaining working input device.
    Returns (device_dict_or_None, used_fallback: bool, errors: list[(index, name, err)]).
    """
    if input_devices is None:
        input_devices = list_input_devices()
    if open_check_fn is None:
        open_check_fn = lambda idx: can_open_input_device(idx, samplerate=samplerate, blocksize=blocksize)
    if default_input_index is None and SD_AVAILABLE and sd is not None:
        try:
            default_pair = sd.default.device
            default_input_index = int(default_pair[0]) if default_pair[0] is not None else None
        except Exception:
            default_input_index = None

    if verbose:
        print("[Voice] Available input devices:")
        for d in input_devices:
            marker = " (system default)" if d["index"] == default_input_index else ""
            print(
                f"  [{d['index']:2d}] {d['name']} ({d['hostapi']}, ch={d['max_input_channels']}, "
                f"sr={d['default_samplerate']:.0f}){marker}"
            )

    if not input_devices:
        return None, False, [(None, "none", "No audio input devices found")]

    by_idx = {d["index"]: d for d in input_devices}
    preferred_candidates = []
    pref_str = str(preferred).strip() if preferred is not None else ""
    auto_mode = pref_str.lower() in ("", "auto")

    if auto_mode:
        preferred_candidates = [d for d in input_devices if is_headset_device(d)]
    else:
        if isinstance(preferred, int) or (pref_str.lstrip("-").isdigit()):
            pref_idx = int(pref_str)
            if pref_idx in by_idx:
                preferred_candidates.append(by_idx[pref_idx])
        else:
            q = pref_str.lower()
            for d in input_devices:
                if q in d["name"].lower():
                    preferred_candidates.append(d)

    ordered = []
    seen = set()
    for d in preferred_candidates:
        if d["index"] not in seen:
            ordered.append(d)
            seen.add(d["index"])

    if default_input_index in by_idx and default_input_index not in seen:
        ordered.append(by_idx[default_input_index])
        seen.add(default_input_index)

    for d in input_devices:
        if d["index"] not in seen:
            ordered.append(d)
            seen.add(d["index"])

    preferred_indices = {d["index"] for d in preferred_candidates}
    errors = []
    for d in ordered:
        ok, err = open_check_fn(d["index"])
        if ok:
            used_fallback = (
                not auto_mode
                and (
                    (bool(preferred_candidates) and (d["index"] not in preferred_indices))
                    or (not preferred_candidates and pref_str != "")
                )
            )
            if verbose:
                if used_fallback:
                    print(
                        f"[Voice] Preferred microphone '{preferred}' unavailable; "
                        f"mic chosen: [{d['index']}] {d['name']} ({d['hostapi']})."
                    )
                elif auto_mode and is_headset_device(d):
                    print(
                        f"[Voice] Mic chosen (headset default): [{d['index']}] {d['name']} ({d['hostapi']})."
                    )
                else:
                    print(f"[Voice] Mic chosen: [{d['index']}] {d['name']} ({d['hostapi']}).")
            return d, used_fallback, errors
        errors.append((d["index"], d["name"], err))
        if verbose:
            print(f"[Voice] Could not open [{d['index']}] {d['name']}: {err}")

    return None, (not auto_mode and bool(preferred_candidates)), errors


class AdaptiveVAD:
    """Adaptive RMS voice activity detector using a 10 s running median noise floor."""

    def __init__(
        self,
        samplerate=16000,
        blocksize=1280,
        window_seconds=10.0,
        multiplier=3.0,
        min_rms=0.005,
        silence_duration_s=0.6,
        min_clip_s=0.6,
    ):
        self.samplerate = int(samplerate)
        self.blocksize = int(blocksize)
        self.block_duration_s = float(self.blocksize) / float(self.samplerate)
        history_len = max(1, int(round(float(window_seconds) / self.block_duration_s)))
        self.rms_history = deque(maxlen=history_len)
        self.multiplier = float(multiplier)
        self.min_rms = float(min_rms)
        self.silence_duration_s = float(silence_duration_s)
        self.min_clip_s = float(min_clip_s)
        self.min_clip_samples = int(round(self.samplerate * self.min_clip_s))
        self.silence_blocks_to_flush = max(1, int(math.ceil(self.silence_duration_s / self.block_duration_s)))

    @staticmethod
    def compute_rms(samples):
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(arr))))

    @property
    def noise_floor(self):
        if not self.rms_history:
            return 0.0
        return float(np.median(self.rms_history))

    @property
    def threshold(self):
        return max(self.min_rms, self.multiplier * self.noise_floor)

    def process_block(self, samples, update_floor=True):
        """Evaluate one audio block; returns (is_speech, rms, threshold, noise_floor)."""
        rms = self.compute_rms(samples)
        floor_before = self.noise_floor
        thr = max(self.min_rms, self.multiplier * floor_before)
        is_speech = rms > thr
        if update_floor:
            self.rms_history.append(rms)
        return is_speech, rms, thr, floor_before

    def is_clip_valid(self, audio_data):
        """Return True when clip duration meets the >= 0.6 s requirement."""
        return len(audio_data) >= self.min_clip_samples


def ensure_listening_beep_file(cache_dir="tts_cache"):
    """Create a cached two-tone listening beep WAV inside tts_cache if missing."""
    os.makedirs(cache_dir, exist_ok=True)
    beep_path = os.path.join(cache_dir, "listening_beep.wav")
    if os.path.exists(beep_path) and os.path.getsize(beep_path) > 0:
        return beep_path

    sr = 22050
    dur1 = int(0.06 * sr)
    dur2 = int(0.08 * sr)
    t1 = np.linspace(0, 0.06, dur1, endpoint=False)
    t2 = np.linspace(0, 0.08, dur2, endpoint=False)
    tone1 = 0.30 * np.hanning(dur1) * np.sin(2.0 * np.pi * 880.0 * t1)
    tone2 = 0.32 * np.hanning(dur2) * np.sin(2.0 * np.pi * 1174.66 * t2)
    samples = np.concatenate([tone1, tone2])
    pcm = np.clip(samples * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(beep_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return beep_path


def play_listening_beep(cache_dir="tts_cache"):
    """Play the cached listening beep from tts_cache."""
    beep_path = ensure_listening_beep_file(cache_dir=cache_dir)
    try:
        if pygame is not None and pygame.mixer.get_init():
            snd = pygame.mixer.Sound(beep_path)
            snd.play()
            return True
    except Exception:
        pass

    try:
        import winsound
        winsound.PlaySound(beep_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    except Exception:
        print("\a", end="", flush=True)
        return False


def ensure_critical_warning_beep_file(cache_dir="tts_cache"):
    """Create a cached short, sharp double warning beep WAV inside tts_cache for critical capture alerts."""
    os.makedirs(cache_dir, exist_ok=True)
    beep_path = os.path.join(cache_dir, "critical_warning_beep.wav")
    if os.path.exists(beep_path) and os.path.getsize(beep_path) > 0:
        return beep_path

    sr = 22050
    dur1 = int(0.065 * sr)
    gap = np.zeros(int(0.030 * sr), dtype=np.float32)
    dur2 = int(0.075 * sr)
    t1 = np.linspace(0, 0.065, dur1, endpoint=False)
    t2 = np.linspace(0, 0.075, dur2, endpoint=False)
    tone1 = 0.45 * np.hanning(dur1) * np.sin(2.0 * np.pi * 2200.0 * t1)
    tone2 = 0.50 * np.hanning(dur2) * np.sin(2.0 * np.pi * 2600.0 * t2)
    samples = np.concatenate([tone1, gap, tone2])
    pcm = np.clip(samples * 32767.0, -32767, 32767).astype(np.int16)

    with wave.open(beep_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return beep_path


def play_critical_warning_beep(cache_dir="tts_cache"):
    """Play a short sharp warning beep (not speech) when critical alerts fire in stub-haptic mode."""
    beep_path = ensure_critical_warning_beep_file(cache_dir=cache_dir)
    try:
        if pygame is not None and pygame.mixer.get_init():
            snd = pygame.mixer.Sound(beep_path)
            snd.play()
            return True
    except Exception:
        pass

    try:
        import winsound
        winsound.PlaySound(beep_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True
    except Exception:
        print("\a", end="", flush=True)
        return False


class VoiceEngine:
    def __init__(
        self,
        wake_word="hey_jarvis",
        wake_engine="vosk",
        wake_keyword="jarvis",
        vosk_model_dir=None,
        vosk_grammar=None,
        vosk_debounce_s=1.5,
        whisper_chunk_s=2.0,
        picovoice_key=None,
        porcupine_sensitivity=0.6,
        wake_phrase=None,
        wake_model_path=None,
        fallback_to_bundled=True,
        wake_threshold=0.6,
        microphone=None,
        vad_min_rms=0.005,
        silence_duration_s=1.0,
        debug_wake=False,
        followup_window_s=8.0,
        command_timeout_s=5.0,
        command_grammar=None,
        whisper_initial_prompt=None,
        nav_only=False,
        on_mic_error=None,
        on_empty_command=None,
        is_tts_busy_fn=None,
        clear_tts_fn=None,
        beep_fn=play_listening_beep,
        on_listening_state_change=None,
        use_whisper=True,
    ):
        # use_whisper=False (Jetson / low-power): skip faster-whisper and use Vosk for everything:
        # the fixed command grammar first, then Vosk free speech for questions.
        self.use_whisper = bool(use_whisper)
        raw_engine = str(wake_engine or "vosk").strip().lower()
        if raw_engine in ("oww", "openwakeword"):
            self.wake_engine = "oww"
        elif raw_engine in ("porcupine", "pvporcupine"):
            self.wake_engine = "porcupine"
        elif raw_engine == "whisper":
            self.wake_engine = "whisper"
        else:
            self.wake_engine = "vosk"

        phrase_cfg = wake_phrase if wake_phrase is not None else wake_word
        self.bundled_model_arg, self.bundled_model_key, self.oww_display_phrase = resolve_wake_phrase(phrase_cfg)
        self.wake_model_arg = self.bundled_model_arg
        self.wake_model_key = self.bundled_model_key
        self.custom_model_path = str(wake_model_path).strip() if wake_model_path else ""
        self.fallback_to_bundled = bool(fallback_to_bundled)
        self.using_custom_model = False

        self.porcupine_keyword = str(wake_keyword or "jarvis").strip().lower() or "jarvis"
        self.vosk_model_dir = str(vosk_model_dir).strip() if vosk_model_dir else os.path.join("models", "vosk", VOSK_MODEL_NAME)
        self.vosk_grammar = list(vosk_grammar) if vosk_grammar else list(DEFAULT_VOSK_GRAMMAR)
        self.vosk_debounce_s = float(vosk_debounce_s)
        self.whisper_chunk_s = max(0.5, float(whisper_chunk_s))
        self.picovoice_key = str(picovoice_key).strip() if picovoice_key is not None else ""
        self.porcupine_sensitivity = max(0.0, min(1.0, float(porcupine_sensitivity)))

        if self.wake_engine == "oww":
            self.display_phrase = self.oww_display_phrase
        else:
            self.display_phrase = self.porcupine_keyword.replace("_", " ").title()
        self.wake_word = self.display_phrase.lower()
        self.wake_threshold = float(wake_threshold)
        self.microphone = microphone
        self.vad_min_rms = float(vad_min_rms)
        self.silence_duration_s = float(silence_duration_s)
        self.debug_wake = bool(debug_wake)
        self.followup_window_s = float(followup_window_s)
        self.command_timeout_s = float(command_timeout_s)
        self.command_grammar = list(command_grammar) if command_grammar else None
        self.whisper_initial_prompt = str(whisper_initial_prompt).strip() if whisper_initial_prompt else None
        self.nav_only = bool(nav_only)
        self.on_mic_error = on_mic_error
        self.on_empty_command = on_empty_command
        self.is_tts_busy_fn = is_tts_busy_fn
        self.clear_tts_fn = clear_tts_fn
        self.beep_fn = beep_fn
        self.on_listening_state_change = on_listening_state_change

        self.samplerate = 16000
        self.blocksize = 1280  # 80 ms chunk for VAD, command capture, and wake detectors
        self.vad = AdaptiveVAD(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            window_seconds=10.0,
            multiplier=3.0,
            min_rms=self.vad_min_rms,
            silence_duration_s=self.silence_duration_s,
            min_clip_s=0.6,
        )

        self.model = None       # faster-whisper command/wake model
        self.vosk_model = None
        self.vosk_rec = None
        self.vosk_cmd_rec = None
        self.vosk_yesno_rec = None
        self.vosk_free_rec = None  # grammar-free Vosk recognizer (used when Whisper is off/unavailable)
        self.active_vosk_command_grammar = None
        self.confirmation_active = False
        self._capturing_audio = False
        self._last_vosk_raw_text = ""
        self._last_vosk_stripped = ""
        self._last_vosk_suggestion = None
        self._last_vosk_confirm = None
        self._vosk_heard_something = False
        self.consecutive_failures = 0
        self.last_transcript_info = {"text": "", "confidence": None, "source": "", "words": []}
        self._last_vosk_partial = ""
        self._last_wake_trigger_mono = -1e9
        self._last_wake_text = ""
        self._whisper_buf = []
        self._whisper_buf_samples = 0
        self._whisper_had_speech = False
        self.porcupine = None   # Picovoice Porcupine detector
        self.porcupine_frame_length = 512
        self._porcupine_pcm_buf = np.empty(0, dtype=np.int16)
        self.oww_model = None   # openWakeWord detector
        self.running = False
        self.selected_device = None
        self.last_wake_delay_ms = None
        self._raw_q = queue.Queue()
        self._command_q = queue.Queue()
        self._followup_deadline = 0.0
        self._followup_pending_after_tts = 0.0
        self._lock = threading.Lock()
        self._debug_counter = 0

    def _load_vosk(self):
        if not VOSK_AVAILABLE or vosk is None:
            raise RuntimeError("vosk is not installed. Run: pip install vosk")
        model_path = ensure_vosk_model(self.vosk_model_dir)
        self.vosk_model = vosk.Model(model_path)
        self.vosk_rec = vosk.KaldiRecognizer(
            self.vosk_model,
            float(self.samplerate),
            json.dumps(self.vosk_grammar),
        )
        self._last_vosk_partial = ""
        self.display_phrase = self.porcupine_keyword.replace("_", " ").title()
        self.wake_word = self.display_phrase.lower()
        self._init_vosk_command_recognizer()
        print(
            f"[Voice] Vosk ready: model='{model_path}' sr={self.samplerate}Hz "
            f"grammar={self.vosk_grammar} debounce={self.vosk_debounce_s:.2f}s"
        )

    def _init_vosk_command_recognizer(self):
        """Initialize fixed-grammar Vosk command recognizer for in-vocab campus phrases."""
        if not VOSK_AVAILABLE or vosk is None or self.vosk_model is None or not self.command_grammar:
            self.vosk_cmd_rec = None
            self.active_vosk_command_grammar = None
            return
        find_word = getattr(self.vosk_model, "vosk_model_find_word", None)
        usable = []
        for phrase in self.command_grammar:
            if phrase == "[unk]":
                usable.append(phrase)
                continue
            tokens = phrase.split()
            if find_word is None or all(find_word(tok) >= 0 for tok in tokens):
                usable.append(phrase)
        if "[unk]" not in usable:
            usable.append("[unk]")
        if len(usable) <= 1:
            self.vosk_cmd_rec = None
            self.active_vosk_command_grammar = None
            return
        self.vosk_cmd_rec = vosk.KaldiRecognizer(
            self.vosk_model,
            float(self.samplerate),
            json.dumps(usable),
        )
        try:
            self.vosk_cmd_rec.SetWords(True)
        except Exception:
            pass
        self.vosk_yesno_rec = vosk.KaldiRecognizer(
            self.vosk_model,
            float(self.samplerate),
            json.dumps(DEFAULT_YESNO_GRAMMAR),
        )
        try:
            self.vosk_yesno_rec.SetWords(True)
        except Exception:
            pass
        self.active_vosk_command_grammar = usable
        print(f"[Voice] Vosk command grammar ready: {len(usable) - 1} in-vocab phrases (+ Whisper fallback).")

    def _resolve_picovoice_key(self):
        env_key = str(os.environ.get("PICOVOICE_ACCESS_KEY") or "").strip()
        if env_key:
            return env_key
        return self.picovoice_key

    def _load_porcupine(self):
        if not PV_AVAILABLE or pvporcupine is None:
            raise RuntimeError("pvporcupine is not installed. Run: pip install pvporcupine")

        access_key = self._resolve_picovoice_key()
        if not access_key:
            raise RuntimeError(
                "Missing Picovoice AccessKey. Set PICOVOICE_ACCESS_KEY env var or 'picovoice_key' in config.json."
            )

        if self.porcupine is not None:
            try:
                self.porcupine.delete()
            except Exception:
                pass
            self.porcupine = None

        self.porcupine = pvporcupine.create(
            access_key=access_key,
            keywords=[self.porcupine_keyword],
            sensitivities=[self.porcupine_sensitivity],
        )
        if int(self.porcupine.sample_rate) != int(self.samplerate):
            raise RuntimeError(
                f"Porcupine sample rate mismatch: expected {self.samplerate}, got {self.porcupine.sample_rate}"
            )
        self.porcupine_frame_length = int(self.porcupine.frame_length)
        self._porcupine_pcm_buf = np.empty(0, dtype=np.int16)
        self.display_phrase = self.porcupine_keyword.replace("_", " ").title()
        self.wake_word = self.display_phrase.lower()
        print(
            f"[Voice] Porcupine ready: keyword='{self.porcupine_keyword}' "
            f"(frame_length={self.porcupine_frame_length}, sr={self.porcupine.sample_rate}Hz, "
            f"sensitivity={self.porcupine_sensitivity:.2f})"
        )

    def _reset_wake_detector(self):
        self._porcupine_pcm_buf = np.empty(0, dtype=np.int16)
        self._last_vosk_partial = ""
        self._whisper_buf = []
        self._whisper_buf_samples = 0
        self._whisper_had_speech = False
        if self.vosk_rec is not None:
            try:
                self.vosk_rec.Reset()
            except Exception:
                pass
        if self.oww_model is not None:
            try:
                self.oww_model.reset()
            except Exception:
                pass

    def _resolve_custom_model_path(self):
        raw = self.custom_model_path
        if not raw:
            return None
        p = Path(raw)
        if not p.is_absolute() and not p.exists():
            repo_rel = Path(__file__).resolve().parent / raw
            if repo_rel.exists():
                p = repo_rel
        return str(p)

    def _load_openwakeword(self):
        if not OWW_AVAILABLE or OpenWakeWordModel is None:
            raise RuntimeError("openwakeword is not installed. Run: pip install openwakeword")

        self.using_custom_model = False
        custom_path = self._resolve_custom_model_path()
        if custom_path:
            if os.path.exists(custom_path):
                framework = "tflite" if custom_path.lower().endswith(".tflite") else "onnx"
                try:
                    self.oww_model = OpenWakeWordModel(
                        wakeword_models=[custom_path],
                        inference_framework=framework,
                    )
                    self.wake_model_arg = custom_path
                    model_keys = list(self.oww_model.models.keys())
                    if model_keys:
                        self.wake_model_key = model_keys[0]
                    self.using_custom_model = True
                    self.display_phrase = self.oww_display_phrase
                    self.wake_word = self.display_phrase.lower()
                    print("[Voice] custom wake model loaded")
                    print(
                        f"[Voice] openWakeWord CUSTOM ready: phrase='{self.display_phrase}' "
                        f"(path='{custom_path}', key='{self.wake_model_key}', "
                        f"threshold={self.wake_threshold:.2f}, framework={framework})"
                    )
                    return
                except Exception as exc:
                    if not self.fallback_to_bundled:
                        raise
                    print(
                        f"[Voice] Failed loading custom model '{custom_path}' ({exc}); "
                        f"falling back to bundled '{self.bundled_model_arg}'."
                    )
            else:
                if not self.fallback_to_bundled:
                    raise FileNotFoundError(f"Custom wake_model_path not found: {custom_path}")
                print(
                    f"[Voice] Custom wake_model_path '{custom_path}' not found; "
                    f"falling back to bundled '{self.bundled_model_arg}'."
                )

        target = self.bundled_model_arg
        framework = "tflite" if target.lower().endswith(".tflite") else "onnx"
        if not target.lower().endswith((".onnx", ".tflite")):
            models_dir = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
            expected = os.path.join(models_dir, f"{target}_v0.1.onnx")
            if not os.path.exists(expected):
                openwakeword.utils.download_models([target])

        self.oww_model = OpenWakeWordModel(
            wakeword_models=[target],
            inference_framework=framework,
        )
        self.wake_model_arg = target
        model_keys = list(self.oww_model.models.keys())
        if model_keys:
            self.wake_model_key = model_keys[0]
        self.display_phrase = self.oww_display_phrase
        self.wake_word = self.display_phrase.lower()
        print(
            f"[Voice] openWakeWord ready: phrase='{self.display_phrase}' "
            f"(model='{self.wake_model_key}', threshold={self.wake_threshold:.2f}, framework={framework})"
        )

    def setup(self):
        if not SD_AVAILABLE and not is_url_microphone(self.microphone):
            return False

        if self.wake_engine == "oww":
            try:
                self._load_openwakeword()
            except Exception as exc:
                print(f"[Voice Error] Failed to initialize openWakeWord: {exc}")
                return False
        elif self.wake_engine == "porcupine":
            try:
                self._load_porcupine()
            except Exception as exc:
                print(f"[Voice Error] Failed to initialize Porcupine: {exc}")
                return False
        elif self.wake_engine == "vosk":
            try:
                self._load_vosk()
            except Exception as exc:
                print(f"[Voice Error] Failed to initialize Vosk: {exc}")
                return False
        elif self.wake_engine == "whisper":
            print(f"[Voice] Whisper wake spotting mode (chunk={self.whisper_chunk_s:.1f}s, keyword='jarvis').")

        if not self.use_whisper and self.wake_engine != "whisper":
            print("[Voice] Whisper disabled (low-power mode) - Vosk handles commands and questions.")
            if not self._init_vosk_free_recognizer():
                print("[Voice] Vosk free speech not available - only fixed commands will be understood.")
            return True

        print("\nLoading Whisper Neural Voice Model (base.en)...")
        try:
            from faster_whisper import WhisperModel
            try:
                self.model = WhisperModel("base.en", device="cuda", compute_type="float16")
            except Exception as cuda_exc:
                print(f"[Voice] CUDA Whisper load failed ({cuda_exc}); falling back to CPU.")
                self.model = WhisperModel("base.en", device="cpu", compute_type="int8")
            print("Whisper Model loaded successfully!")
            return True
        except Exception as exc:
            print(f"Failed to load Whisper model: {exc}")
            if self.wake_engine != "whisper" and self._init_vosk_free_recognizer():
                print("[Voice] Using Vosk free speech recognition instead of Whisper.")
                return True
            return False

    def _init_vosk_free_recognizer(self):
        """Create a grammar-free Vosk recognizer (free speech) from the loaded Vosk model."""
        if not VOSK_AVAILABLE or vosk is None:
            return False
        if self.vosk_model is None:
            try:
                self.vosk_model = vosk.Model(ensure_vosk_model(self.vosk_model_dir))
            except Exception as exc:
                print(f"[Voice] Could not load Vosk model for free speech: {exc}")
                return False
        try:
            self.vosk_free_rec = vosk.KaldiRecognizer(self.vosk_model, float(self.samplerate))
            try:
                self.vosk_free_rec.SetWords(True)
            except Exception:
                pass
        except Exception as exc:
            print(f"[Voice] Could not create Vosk free speech recognizer: {exc}")
            self.vosk_free_rec = None
            return False
        return True

    def _transcribe_with_vosk_free(self, audio_data, allow_yn=False):
        """Free-speech transcription with Vosk (no grammar). Returns last_transcript_info."""
        rec = self.vosk_free_rec
        try:
            rec.Reset()
            rec.AcceptWaveform(self._to_pcm16(audio_data).tobytes())
            res = json.loads(rec.FinalResult() or "{}")
        except Exception as exc:
            print(f"[Voice] Vosk free speech failed: {exc}")
            return self.last_transcript_info
        raw_text, conf, word_items = self._extract_vosk_result(res)
        text = filter_voice_transcript(raw_text, allow_yesno=allow_yn)
        self.last_transcript_info = {
            "text": text,
            "confidence": conf,
            "source": "vosk_free",
            "heard_text": raw_text,
            "words": word_items,
        }
        return self.last_transcript_info

    def open_followup_window(self, duration_s=None):
        """Open wake-free follow-up listening window once Jarvis finishes speaking (disabled in nav_only)."""
        if self.nav_only:
            with self._lock:
                self._followup_pending_after_tts = 0.0
            return
        dur = self.followup_window_s if duration_s is None else float(duration_s)
        with self._lock:
            self._followup_pending_after_tts = dur

    def _notify_listening_state(self):
        cb = getattr(self, "on_listening_state_change", None)
        if cb is not None:
            try:
                cb(bool(self._capturing_audio or self.confirmation_active))
            except Exception:
                pass

    def _set_capturing_audio(self, capturing):
        self._capturing_audio = bool(capturing)
        self._notify_listening_state()

    def set_confirmation_active(self, active):
        """Enable/disable dedicated Vosk yes/no confirmation grammar mode."""
        self.confirmation_active = bool(active)
        self._notify_listening_state()

    def open_confirmation_window(self, duration_s=6.0):
        """
        Activate wake-free yes/no confirmation capture once Jarvis finishes speaking
        ("Did you mean <place>? Say yes or no."), even when nav_only=True.
        """
        self.confirmation_active = True
        self._notify_listening_state()
        with self._lock:
            self._followup_pending_after_tts = float(duration_s)

    def _is_tts_busy(self):
        if self.is_tts_busy_fn is None:
            return False
        try:
            return bool(self.is_tts_busy_fn())
        except Exception:
            return False

    @staticmethod
    def _extract_vosk_result(res_json):
        """Parse Vosk FinalResult dict -> (text, avg_word_conf, word_items)."""
        raw_text = str(res_json.get("text") or "").strip()
        word_items = [w for w in (res_json.get("result") or []) if isinstance(w, dict)]
        confs = [float(w["conf"]) for w in word_items if "conf" in w]
        avg_conf = (sum(confs) / len(confs)) if confs else None
        return raw_text, avg_conf, word_items

    def _transcribe_with_vosk_grammar(self, audio_data, yesno_only=False):
        """
        Recognize command (or yes/no confirmation) via Vosk with SetWords(True).
        Accepts a result ONLY if (after stripping [unk]) it matches exactly ONE full
        grammar phrase; rejects chained word salad.
        Returns (filtered_text, avg_word_confidence_or_None, word_items).
        """
        self._last_vosk_raw_text = ""
        self._last_vosk_stripped = ""
        self._last_vosk_suggestion = None
        self._last_vosk_confirm = None
        self._vosk_heard_something = False
        allow_yn = bool(yesno_only or self.confirmation_active)
        rec = self.vosk_yesno_rec if allow_yn else self.vosk_cmd_rec
        if rec is None or audio_data is None or len(audio_data) == 0:
            return "", None, []
        try:
            rec.Reset()
            pcm16 = self._to_pcm16(audio_data)
            rec.AcceptWaveform(pcm16.tobytes())
            res = json.loads(rec.FinalResult() or "{}")
            raw_text, raw_conf, word_items = self._extract_vosk_result(res)
            self._last_vosk_raw_text = raw_text
            self._vosk_heard_something = bool(raw_text.strip())
            if not raw_text:
                return "", raw_conf, word_items

            kept_tokens = [
                tok for tok in raw_text.split()
                if tok.lower() not in ("[unk]", "<unk>")
            ]
            stripped = _clean_grammar_phrase(" ".join(kept_tokens))
            self._last_vosk_stripped = stripped
            kept_confs = [
                float(w["conf"])
                for w in word_items
                if "conf" in w and str(w.get("word") or "").lower() not in ("[unk]", "<unk>")
            ]
            avg_conf = (sum(kept_confs) / len(kept_confs)) if kept_confs else raw_conf
            if not stripped:
                return "", avg_conf, word_items

            if allow_yn:
                valid_phrases = {
                    _clean_grammar_phrase(p)
                    for p in DEFAULT_YESNO_GRAMMAR
                    if p != "[unk]"
                }
                if stripped not in valid_phrases:
                    print(f"[Vosk Yes/No Rejected]: {stripped!r} (raw={raw_text!r})")
                    return "", avg_conf, word_items
                filtered = filter_voice_transcript(stripped, allow_yesno=True)
                if filtered:
                    conf_disp = f"{avg_conf:.2f}" if avg_conf is not None else "n/a"
                    print(f"[Vosk Yes/No]: {filtered!r} (conf={conf_disp})")
                return filtered, avg_conf, word_items

            src_grammar = (
                self.active_vosk_command_grammar
                if self.active_vosk_command_grammar is not None
                else (self.command_grammar or [])
            )
            valid_phrases = {
                _clean_grammar_phrase(p)
                for p in src_grammar
                if p != "[unk]"
            }

            match_status, matched_p, close_list, match_score = match_vosk_grammar_candidate(stripped, valid_phrases)
            if match_status == "exact":
                candidate = matched_p
            elif match_status == "direct":
                print(f"[Vosk Near-Match]: {stripped!r} -> {matched_p!r} (score={match_score:.2f})")
                candidate = matched_p
            elif match_status == "confirm":
                print(f"[Vosk Confirm Near-Match]: {stripped!r} -> {close_list[:3]}")
                self._last_vosk_confirm = {
                    "phrase": matched_p,
                    "heard": stripped,
                    "candidates": close_list,
                    "score": match_score,
                }
                return matched_p, avg_conf, word_items
            elif match_status == "suggest":
                self._last_vosk_suggestion = matched_p
                print(f"[Vosk Rejected + Suggest]: {stripped!r} -> 'Say {matched_p}' (score={match_score:.2f})")
                return "", avg_conf, word_items
            else:
                print(f"[Vosk Rejected]: multi-phrase/word salad {stripped!r} (raw={raw_text!r})")
                return "", avg_conf, word_items

            filtered = filter_voice_transcript(candidate, allow_yesno=False)
            if filtered:
                conf_disp = f"{avg_conf:.2f}" if avg_conf is not None else "n/a"
                tag = "Vosk Near-Match" if match_status == "direct" else "Vosk Command"
                print(f"[{tag}]: {filtered!r} (conf={conf_disp})")
            return filtered, avg_conf, word_items
        except Exception as exc:
            print(f"[Voice] Vosk command recognition failed ({exc}); falling back to Whisper.")
            return "", None, []

    def transcribe_command_with_confidence(self, audio_data, yesno_only=False):
        """Transcribe audio via Vosk (SetWords confidence) or Whisper fallback, storing last_transcript_info."""
        self.last_transcript_info = {"text": "", "confidence": None, "source": "", "words": []}
        if audio_data is None or len(audio_data) == 0:
            return self.last_transcript_info

        allow_yn = bool(yesno_only or self.confirmation_active)
        rec = self.vosk_yesno_rec if allow_yn else self.vosk_cmd_rec
        vosk_text, avg_conf, word_items = self._transcribe_with_vosk_grammar(audio_data, yesno_only=allow_yn)
        if vosk_text:
            pending_conf = self._last_vosk_confirm
            if pending_conf is not None:
                self.last_transcript_info = {
                    "text": vosk_text,
                    "confidence": avg_conf,
                    "source": "vosk_confirm",
                    "needs_confirmation": True,
                    "heard_text": pending_conf.get("heard", self._last_vosk_stripped),
                    "candidates": pending_conf.get("candidates", []),
                    "words": word_items,
                }
            else:
                self.last_transcript_info = {
                    "text": vosk_text,
                    "confidence": avg_conf,
                    "source": "vosk_yesno" if allow_yn else "vosk",
                    "needs_confirmation": False,
                    "words": word_items,
                }
            return self.last_transcript_info

        # In nav_only mode, never fall back to Whisper for commands (Vosk grammar only).
        if self.nav_only:
            self.last_transcript_info = {
                "text": "",
                "confidence": avg_conf,
                "source": "vosk_rejected" if self._vosk_heard_something else "vosk_empty",
                "heard_text": self._last_vosk_stripped,
                "suggestion": self._last_vosk_suggestion,
                "words": word_items,
            }
            return self.last_transcript_info

        if self.model is None:
            if self.vosk_free_rec is not None:
                return self._transcribe_with_vosk_free(audio_data, allow_yn=allow_yn)
            return self.last_transcript_info

        kwargs = {"language": "en"}
        if self.whisper_initial_prompt:
            kwargs["initial_prompt"] = self.whisper_initial_prompt
        try:
            segments, _ = self.model.transcribe(audio_data, **kwargs)
        except TypeError:
            segments, _ = self.model.transcribe(audio_data, language="en")
        seg_list = list(segments)

        # Reject Whisper output when no_speech_prob > 0.5
        ns_probs = [
            float(getattr(s, "no_speech_prob"))
            for s in seg_list
            if getattr(s, "no_speech_prob", None) is not None
        ]
        if ns_probs and (sum(ns_probs) / len(ns_probs)) > 0.5:
            return self.last_transcript_info
        kept_segs = [
            s for s in seg_list
            if getattr(s, "no_speech_prob", None) is None or float(getattr(s, "no_speech_prob")) <= 0.5
        ]
        if not kept_segs:
            return self.last_transcript_info

        raw = " ".join(segment.text for segment in kept_segs).strip()
        logprobs = [float(getattr(s, "avg_logprob")) for s in kept_segs if getattr(s, "avg_logprob", None) is not None]
        w_conf = min(1.0, math.exp(sum(logprobs) / len(logprobs))) if logprobs else None
        filtered = filter_voice_transcript(raw, allow_yesno=allow_yn)
        self.last_transcript_info = {
            "text": filtered,
            "confidence": w_conf,
            "source": "whisper",
            "words": [],
        }
        return self.last_transcript_info

    def _transcribe_audio(self, audio_data):
        info = self.transcribe_command_with_confidence(audio_data)
        return info["text"]

    def _drain_raw_queue(self, max_blocks=None):
        drained = 0
        while not self._raw_q.empty():
            if max_blocks is not None and drained >= max_blocks:
                break
            try:
                self._raw_q.get_nowait()
                drained += 1
            except queue.Empty:
                break

    def _capture_utterance(self, timeout_s=5.0, pre_roll=None, play_beep=True):
        """
        Capture one spoken utterance using adaptive VAD.
        Stops early after 0.6 s of silence following speech, or returns None on timeout.
        Accepts clips >= 0.6 s.
        """
        if play_beep and self.beep_fn is not None:
            self.beep_fn()
            # Discard brief beep acoustic bleed (~160 ms = 2 blocks)
            time.sleep(0.16)
            self._drain_raw_queue()

        buffer = list(pre_roll) if pre_roll else []
        speaking = False
        silence_blocks = 0
        deadline = time.monotonic() + float(timeout_s)
        max_utterance_deadline = deadline

        while self.running:
            now = time.monotonic()
            limit = max_utterance_deadline if speaking else deadline
            if now >= limit:
                break
            wait_s = min(0.2, max(0.02, limit - now))
            try:
                chunk = self._raw_q.get(timeout=wait_s)
            except queue.Empty:
                continue

            is_speech, rms, thr, floor = self.vad.process_block(chunk, update_floor=not speaking)
            if self.debug_wake and (is_speech or (self._debug_counter % 6 == 0)):
                print(
                    f"[Command VAD] speech={is_speech} rms={rms:.5f} "
                    f"floor={floor:.5f} thr={thr:.5f} silence_blocks={silence_blocks}"
                )
            self._debug_counter += 1

            if is_speech:
                if not speaking:
                    speaking = True
                    # Give active speaker enough ceiling from speech onset (bounded by 10 s max)
                    max_utterance_deadline = max(max_utterance_deadline, time.monotonic() + float(timeout_s))
                silence_blocks = 0
                buffer.append(chunk)
            elif speaking:
                silence_blocks += 1
                buffer.append(chunk)
                if silence_blocks >= self.vad.silence_blocks_to_flush:
                    break
            else:
                # Keep 1 block of pre-roll before speech onset
                if pre_roll is None:
                    buffer = [chunk]

        if not speaking or not buffer:
            return None

        audio_data = np.concatenate(buffer).astype(np.float32)
        if not self.vad.is_clip_valid(audio_data):
            if self.debug_wake:
                print(
                    f"[Command VAD] Dropped clip too short: "
                    f"{len(audio_data)/self.samplerate:.2f}s (< {self.vad.min_clip_s:.2f}s)"
                )
            return None
        return audio_data

    @staticmethod
    def _to_pcm16(chunk):
        """Convert float32 [-1, 1] mono samples into contiguous int16 PCM for openWakeWord."""
        arr = np.asarray(chunk, dtype=np.float32)
        return np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)

    def _score_wake_chunk(self, chunk):
        """Run openWakeWord on an 80 ms float32 chunk (converted to int16) and return float score."""
        if self.oww_model is None:
            return 0.0
        pcm16 = self._to_pcm16(chunk)
        preds = self.oww_model.predict(pcm16)
        if not preds:
            return 0.0
        if self.wake_model_key in preds:
            return float(preds[self.wake_model_key])
        return float(max(preds.values()))

    def _process_porcupine_chunk(self, chunk):
        """
        Convert 16 kHz mono audio into contiguous int16 PCM and feed exact
        porcupine.frame_length slices to pvporcupine. Returns True on keyword hit.
        """
        if self.porcupine is None:
            return False
        arr = np.asarray(chunk)
        if arr.dtype == np.int16:
            pcm16 = np.ascontiguousarray(arr.reshape(-1), dtype=np.int16)
        else:
            pcm16 = self._to_pcm16(arr.reshape(-1))
        if pcm16.size == 0:
            return False

        buf = (
            np.concatenate((self._porcupine_pcm_buf, pcm16))
            if self._porcupine_pcm_buf.size > 0
            else pcm16
        )
        frame_len = int(getattr(self.porcupine, "frame_length", self.porcupine_frame_length))
        detected = False
        offset = 0
        while offset + frame_len <= buf.size:
            frame = np.ascontiguousarray(buf[offset : offset + frame_len], dtype=np.int16)
            offset += frame_len
            if int(self.porcupine.process(frame)) >= 0:
                detected = True
                break
        if detected:
            self._porcupine_pcm_buf = np.empty(0, dtype=np.int16)
        else:
            self._porcupine_pcm_buf = buf[offset:].copy() if offset < buf.size else np.empty(0, dtype=np.int16)
        return detected

    def _process_vosk_chunk(self, chunk, now_mono=None):
        """
        Feed 16 kHz mono audio (float32 or int16) into Vosk KaldiRecognizer and check both
        partial and final results for 'jarvis' with debounce (default 1.5 s).
        Returns (triggered: bool, source: str, text: str).
        """
        if self.vosk_rec is None:
            return False, "", ""
        now = time.monotonic() if now_mono is None else float(now_mono)
        arr = np.asarray(chunk)
        pcm16 = (
            np.ascontiguousarray(arr.reshape(-1), dtype=np.int16)
            if arr.dtype == np.int16
            else self._to_pcm16(arr.reshape(-1))
        )
        if pcm16.size == 0:
            return False, "", ""

        is_final = bool(self.vosk_rec.AcceptWaveform(pcm16.tobytes()))
        if is_final:
            res = json.loads(self.vosk_rec.Result() or "{}")
            source = "final"
            text = str(res.get("text") or "").strip()
            self._last_vosk_partial = ""
            if self.debug_wake and text:
                print(f"[Wake Debug] vosk final='{text}'")
        else:
            res = json.loads(self.vosk_rec.PartialResult() or "{}")
            source = "partial"
            text = str(res.get("partial") or "").strip()
            if self.debug_wake and text and text != self._last_vosk_partial:
                print(f"[Wake Debug] vosk partial='{text}'")
            if text:
                self._last_vosk_partial = text

        if re.search(r"\bjarvis\b", text.lower()):
            if (now - self._last_wake_trigger_mono) >= self.vosk_debounce_s:
                self._last_wake_trigger_mono = now
                self._last_wake_text = text
                try:
                    self.vosk_rec.Reset()
                except Exception:
                    pass
                self._last_vosk_partial = ""
                return True, source, text
            if self.debug_wake:
                print(f"[Wake Debug] vosk debounced {source}='{text}'")

        return False, source, text

    def _process_whisper_chunk(self, chunk, is_speech=True, now_mono=None):
        """
        Accumulate 2.0 s continuous 16 kHz chunks and transcribe with Whisper when speech is present.
        Triggers wake when transcript contains 'jarvis'.
        """
        now = time.monotonic() if now_mono is None else float(now_mono)
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False, ""

        self._whisper_buf.append(arr)
        self._whisper_buf_samples += int(arr.size)
        if is_speech:
            self._whisper_had_speech = True

        target_samples = int(round(self.whisper_chunk_s * self.samplerate))
        if self._whisper_buf_samples < target_samples:
            return False, ""

        audio_win = np.concatenate(self._whisper_buf).astype(np.float32)
        had_speech = self._whisper_had_speech
        self._whisper_buf = []
        self._whisper_buf_samples = 0
        self._whisper_had_speech = False

        if not had_speech and self.vad.compute_rms(audio_win) <= self.vad_min_rms:
            return False, ""

        transcript = self._transcribe_audio(audio_win)
        if self.debug_wake and transcript:
            print(f"[Wake Debug] whisper chunk='{transcript}'")
        if re.search(r"\bjarvis\b", transcript.lower()):
            if (now - self._last_wake_trigger_mono) >= self.vosk_debounce_s:
                self._last_wake_trigger_mono = now
                self._last_wake_text = transcript
                return True, transcript
        return False, transcript

    def _open_input_stream(self, dev, callback):
        """Phone microphone over Wi-Fi, or a local sound card through sounddevice."""
        if dev.get("index") == "phone":
            return HttpWavInputStream(dev["name"], self.samplerate, self.blocksize, callback)
        return sd.InputStream(
            samplerate=self.samplerate,
            blocksize=self.blocksize,
            device=dev["index"],
            dtype="float32",
            channels=1,
            callback=callback,
        )

    def start_listening_for_wakeword(self, callback):
        if not self.setup():
            return False

        self.running = True

        def listen_thread():
            last_error_spoken = 0.0
            while self.running:
                if is_url_microphone(self.microphone):
                    dev, errors = {"index": "phone", "name": str(self.microphone).strip()}, []
                else:
                    dev, _used_fallback, errors = select_input_device(
                        preferred=self.microphone,
                        samplerate=self.samplerate,
                        blocksize=self.blocksize,
                        verbose=True,
                    )
                if dev is None:
                    err_summary = "; ".join(f"[{idx}] {name}: {e}" for idx, name, e in errors) or "No input devices"
                    print(f"[Voice Error] Microphone not available: {err_summary}")
                    if self.on_mic_error is not None and (time.monotonic() - last_error_spoken > 15.0):
                        try:
                            self.on_mic_error(err_summary)
                        except Exception:
                            pass
                        last_error_spoken = time.monotonic()
                    time.sleep(5.0)
                    continue

                self.selected_device = dev
                self._drain_raw_queue()
                self._reset_wake_detector()

                pending_samples = np.empty(0, dtype=np.float32)

                def audio_callback(indata, frames, time_info, status):
                    nonlocal pending_samples
                    if status:
                        print(f"[Voice Audio Status]: {status}")
                    if not self.running:
                        return
                    mono = indata[:, 0].copy() if indata.ndim > 1 else indata.flatten().copy()
                    if len(mono) == self.blocksize and pending_samples.size == 0:
                        self._raw_q.put(mono)
                        return
                    pending_samples = np.concatenate((pending_samples, mono))
                    while len(pending_samples) >= self.blocksize:
                        self._raw_q.put(pending_samples[: self.blocksize].copy())
                        pending_samples = pending_samples[self.blocksize :]

                try:
                    with self._open_input_stream(dev, audio_callback) as stream:
                        engine_label = {
                            "vosk": "Vosk",
                            "porcupine": "Porcupine",
                            "oww": "openWakeWord",
                            "whisper": "Whisper",
                        }.get(self.wake_engine, self.wake_engine)
                        if self.wake_engine == "vosk":
                            extra = f"grammar={self.vosk_grammar} debounce={self.vosk_debounce_s:.2f}s"
                        elif self.wake_engine == "porcupine":
                            extra = f"frame_length={self.porcupine_frame_length} sens={self.porcupine_sensitivity:.2f}"
                        elif self.wake_engine == "whisper":
                            extra = f"chunk={self.whisper_chunk_s:.1f}s"
                        else:
                            extra = f"model={self.wake_model_key} thr={self.wake_threshold:.2f}"
                        print(
                            f"\n{engine_label} Engine Online on [{dev['index']}] {dev['name']} "
                            f"(sr={stream.samplerate:.0f}Hz ch={stream.channels} block={stream.blocksize} dtype={stream.dtype} {extra}). "
                            f"Listening for '{self.display_phrase}'..."
                        )
                        win_start = time.monotonic()
                        win_peak_score = 0.0
                        win_peak_rms = 0.0
                        win_chunks = 0
                        logged_speech_pcm = False
                        was_speech = False
                        last_speech_time = None
                        speech_end_time = None

                        while self.running:
                            # Activate pending wake-free follow-up window once TTS stops speaking
                            pending_dur = 0.0
                            with self._lock:
                                if self._followup_pending_after_tts > 0.0 and not self._is_tts_busy():
                                    pending_dur = self._followup_pending_after_tts
                                    self._followup_pending_after_tts = 0.0

                            if pending_dur > 0.0:
                                print(f"[Voice] Follow-up window active ({pending_dur:.0f}s, no wake word needed)...")
                                self._set_capturing_audio(True)
                                try:
                                    self._drain_raw_queue()
                                    followup_audio = self._capture_utterance(
                                        timeout_s=pending_dur,
                                        play_beep=True,
                                    )
                                finally:
                                    self._set_capturing_audio(False)
                                if followup_audio is not None:
                                    text = self._transcribe_audio(followup_audio)
                                    print(f"[Voice Follow-up]: {text!r}")
                                    if text:
                                        self.confirmation_active = False
                                        self._notify_listening_state()
                                        if self.clear_tts_fn is not None:
                                            self.clear_tts_fn()
                                        callback(text)
                                    else:
                                        self.confirmation_active = False
                                        self._notify_listening_state()
                                else:
                                    self.confirmation_active = False
                                    self._notify_listening_state()
                                    print("[Voice] Follow-up window ended; returning to wake-word mode.")
                                self._reset_wake_detector()
                                self._drain_raw_queue()
                                win_start = time.monotonic()
                                win_peak_score = 0.0
                                win_peak_rms = 0.0
                                win_chunks = 0
                                was_speech = False
                                last_speech_time = None
                                speech_end_time = None
                                continue

                            if getattr(stream, "failed", None) is not None:
                                raise RuntimeError(f"phone microphone stopped: {stream.failed}")
                            try:
                                chunk = self._raw_q.get(timeout=0.2)
                            except queue.Empty:
                                continue

                            is_speech, rms, thr, floor = self.vad.process_block(chunk, update_floor=True)
                            now = time.monotonic()
                            if is_speech:
                                was_speech = True
                                last_speech_time = now
                                speech_end_time = None
                            elif was_speech:
                                was_speech = False
                                speech_end_time = now

                            self._debug_counter += 1
                            win_peak_rms = max(win_peak_rms, float(rms))
                            win_chunks += 1

                            triggered = False
                            score = 0.0
                            wake_detail = ""
                            if self.wake_engine == "vosk":
                                triggered, vosk_src, vosk_txt = self._process_vosk_chunk(chunk, now_mono=now)
                                if triggered:
                                    wake_detail = f"vosk {vosk_src}='{vosk_txt}'"
                            elif self.wake_engine == "porcupine":
                                triggered = self._process_porcupine_chunk(chunk)
                                wake_detail = f"porcupine sens={self.porcupine_sensitivity:.2f}"
                                if self.debug_wake and is_speech and not logged_speech_pcm:
                                    pcm_dbg = self._to_pcm16(chunk)
                                    print(
                                        f"[Wake Debug] Speech int16 to Porcupine (frame_length={self.porcupine_frame_length}): "
                                        f"dtype={pcm_dbg.dtype} min={int(pcm_dbg.min())} max={int(pcm_dbg.max())} "
                                        f"rms={rms:.5f} (sr={stream.samplerate:.0f}Hz ch={stream.channels})"
                                    )
                                    logged_speech_pcm = True
                            elif self.wake_engine == "whisper":
                                triggered, w_txt = self._process_whisper_chunk(chunk, is_speech=is_speech, now_mono=now)
                                if triggered:
                                    wake_detail = f"whisper='{w_txt}'"
                            else:
                                score = self._score_wake_chunk(chunk)
                                win_peak_score = max(win_peak_score, float(score))
                                wake_detail = f"oww score={score:.3f}"

                                if self.debug_wake and is_speech and not logged_speech_pcm:
                                    pcm_dbg = self._to_pcm16(chunk)
                                    print(
                                        f"[Wake Debug] Speech frame to predict(): dtype={pcm_dbg.dtype} "
                                        f"shape={pcm_dbg.shape} min={int(pcm_dbg.min())} max={int(pcm_dbg.max())} "
                                        f"rms={rms:.5f} (sr={stream.samplerate:.0f}Hz ch={stream.channels})"
                                    )
                                    logged_speech_pcm = True

                                if self.debug_wake and (now - win_start >= 1.0):
                                    print(
                                        f"[Wake Debug 1s] model={self.wake_model_key} "
                                        f"peak_score={win_peak_score:.3f} (thr={self.wake_threshold:.2f}) | "
                                        f"peak_rms={win_peak_rms:.5f} floor={floor:.5f} vad_thr={thr:.5f} chunks={win_chunks}"
                                    )
                                    win_start = now
                                    win_peak_score = 0.0
                                    win_peak_rms = 0.0
                                    win_chunks = 0

                                triggered = score > self.wake_threshold

                            if triggered:
                                ref_end = speech_end_time if speech_end_time is not None else last_speech_time
                                done_ts = time.monotonic()
                                delay_ms = (
                                    max(0.0, (done_ts - ref_end) * 1000.0)
                                    if (ref_end is not None and (done_ts - ref_end) <= 5.0)
                                    else 0.0
                                )
                                self.last_wake_delay_ms = delay_ms
                                print(f"[Wake Detected] '{self.display_phrase}' ({wake_detail})")
                                if self.debug_wake:
                                    print(
                                        f"[Wake Debug] engine={self.wake_engine} "
                                        f"end_of_speech_to_wake={delay_ms:.1f} ms"
                                    )
                                self._reset_wake_detector()
                                self._set_capturing_audio(True)
                                try:
                                    if self.clear_tts_fn is not None:
                                        try:
                                            self.clear_tts_fn()
                                        except Exception:
                                            pass
                                    cmd_audio = self._capture_utterance(
                                        timeout_s=self.command_timeout_s,
                                        play_beep=True,
                                    )
                                finally:
                                    self._set_capturing_audio(False)
                                cmd_text = self._transcribe_audio(cmd_audio) if cmd_audio is not None else ""
                                if cmd_text:
                                    self.consecutive_failures = 0
                                    cmd_src = self.last_transcript_info.get("source") or "voice"
                                    print(f"[Voice Command ({cmd_src})]: {cmd_text!r}")
                                    callback(cmd_text)
                                else:
                                    self.consecutive_failures += 1
                                    print("[Voice] Empty command or silence after wake trigger.")
                                    if self.on_empty_command is not None:
                                        try:
                                            sig = inspect.signature(self.on_empty_command)
                                            if len(sig.parameters) >= 1:
                                                info = dict(self.last_transcript_info or {})
                                                info["failure_count"] = self.consecutive_failures
                                                self.on_empty_command(info)
                                            else:
                                                self.on_empty_command()
                                        except Exception:
                                            pass
                                self._reset_wake_detector()
                                self._drain_raw_queue()
                                win_start = time.monotonic()
                                win_peak_score = 0.0
                                win_peak_rms = 0.0
                                win_chunks = 0
                                was_speech = False
                                last_speech_time = None
                                speech_end_time = None

                except Exception as exc:
                    print(f"[Voice Error] Stream failed on [{dev['index']}] {dev['name']}: {exc}")
                    if self.on_mic_error is not None and (time.monotonic() - last_error_spoken > 15.0):
                        try:
                            self.on_mic_error(str(exc))
                        except Exception:
                            pass
                        last_error_spoken = time.monotonic()
                    time.sleep(5.0)

        def _thread_runner():
            try:
                listen_thread()
            finally:
                if self.porcupine is not None:
                    try:
                        self.porcupine.delete()
                    except Exception:
                        pass
                    self.porcupine = None

        self._listen_thread = threading.Thread(target=_thread_runner, daemon=True)
        self._listen_thread.start()
        return True

    def listen_for_command(self, timeout=5.0):
        """Capture and transcribe a single command with adaptive VAD and 0.6 s early-stop."""
        if not self.running:
            return ""

        print("\nListening for your command...")
        self._drain_raw_queue()
        audio_data = self._capture_utterance(timeout_s=timeout, play_beep=False)
        if audio_data is None:
            print("No command heard.")
            return ""
        text = self._transcribe_audio(audio_data)
        return text

    def stop(self):
        self.running = False
        listen_t = getattr(self, "_listen_thread", None)
        if listen_t is not None and listen_t.is_alive() and threading.current_thread() is not listen_t:
            listen_t.join(timeout=1.5)
        if self.porcupine is not None:
            try:
                self.porcupine.delete()
            except Exception:
                pass
            self.porcupine = None
