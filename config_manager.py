import json
import os

DEFAULT_MODES = {
    "indoor": {
        "depth_checkpoint": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        "depth_scale": 1.0,
        "warning_distance_steps": 4,
        "clear_corridor_distance_meters": 3.0,
        "wall_distance_meters": 2.5,
        "stair_threshold_down_meters": 0.15,
        "stair_threshold_up_meters": 0.12,
        "stair_max_range_meters": 3.5,
        "camera_height_meters": 1.25,
        "valid_nav_classes": [
            "person",
            "bicycle",
            "fire hydrant",
            "bench",
            "dog",
            "cat"
        ]
    },
    "outdoor": {
        "depth_checkpoint": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        "depth_scale": 1.0,
        "warning_distance_steps": 5,
        "clear_corridor_distance_meters": 5.0,
        "wall_distance_meters": 4.0,
        "stair_threshold_down_meters": 0.18,
        "stair_threshold_up_meters": 0.15,
        "stair_max_range_meters": 4.0,
        "camera_height_meters": 1.25,
        "valid_nav_classes": [
            "car",
            "person",
            "bicycle",
            "motorcycle",
            "bus",
            "truck",
            "fire hydrant",
            "bench",
            "dog",
            "cat"
        ]
    }
}

DEFAULT_CONFIG = {
    "active_campus": "siddaganga_mutt",
    "current_mode": "outdoor",
    "nav_only": True,
    "debug_depth": False,
    "debug_stairs": False,
    "step_length_meters": 0.75,
    "arrival_radius_meters": 10.0,
    "water_caution_radius_meters": 25.0,
    "turn_now_distance_meters": 7.0,
    "gps_max_accuracy_m": 25.0,
    "gps_start_max_accuracy_m": 30.0,
    "dataset_root": "../jarvis_datasets",
    "camera_url": "http://172.19.69.26:8080/video",
    "show_window": True,
    "microphone": "auto",
    "wake_engine": "vosk",
    "wake_keyword": "jarvis",
    "vosk_model_dir": "models/vosk/vosk-model-small-en-us-0.15",
    "vosk_grammar": ["jarvis", "hey jarvis", "[unk]"],
    "vosk_debounce_s": 1.5,
    "wake_whisper_chunk_s": 2.0,
    "picovoice_key": "",
    "porcupine_sensitivity": 0.6,
    "wake_phrase": "hey_jarvis",
    "wake_model_path": "",
    "wake_fallback_to_bundled": True,
    "wake_threshold": 0.6,
    "vad_min_rms": 0.005,
    "modes": DEFAULT_MODES
}

def find_config_path(override_path=None):
    if override_path and os.path.exists(override_path):
        return override_path
    candidates = [
        "config.json",
        os.path.join(os.path.dirname(__file__), "config.json"),
        os.path.join(os.path.dirname(__file__), "..", "..", "config.json"),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    # Default to config.json in directory of this file
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "config.json"))

def load_config(path=None):
    cfg_path = find_config_path(path)
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r") as f:
                data = json.load(f)
            # Ensure modes exist
            if "modes" not in data:
                data["modes"] = DEFAULT_MODES
            else:
                for m in ("indoor", "outdoor"):
                    if m not in data["modes"]:
                        data["modes"][m] = DEFAULT_MODES[m]
                    else:
                        for k, v in DEFAULT_MODES[m].items():
                            data["modes"][m].setdefault(k, v)
            if "current_mode" not in data and "last_used_mode" not in data:
                data["current_mode"] = "outdoor"
            return data
        except Exception as e:
            print(f"[ConfigManager] Warning: failed reading {cfg_path}: {e}")
    return json.loads(json.dumps(DEFAULT_CONFIG))

def save_config(config_data, path=None):
    cfg_path = find_config_path(path)
    try:
        tmp_path = cfg_path + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(config_data, f, indent=2)
        if os.path.exists(cfg_path):
            os.replace(tmp_path, cfg_path)
        else:
            os.rename(tmp_path, cfg_path)
        return True
    except Exception as e:
        print(f"[ConfigManager] Error: failed saving {cfg_path}: {e}")
        return False

def get_active_mode(config_data=None):
    if config_data is None:
        config_data = load_config()
    return config_data.get("current_mode") or config_data.get("last_used_mode", "outdoor")

def get_active_profile(config_data=None, mode=None):
    if config_data is None:
        config_data = load_config()
    if mode is None:
        mode = get_active_mode(config_data)
    modes = config_data.get("modes", DEFAULT_MODES)
    return modes.get(mode, modes.get("outdoor", DEFAULT_MODES["outdoor"]))

def set_active_mode(mode, path=None):
    mode = mode.lower().strip()
    if mode not in ("indoor", "outdoor"):
        raise ValueError(f"Invalid mode: '{mode}'. Must be 'indoor' or 'outdoor'.")
    cfg = load_config(path)
    cfg["current_mode"] = mode
    cfg["last_used_mode"] = mode
    save_config(cfg, path)
    return cfg

def get_step_length(config_data=None, path=None):
    if config_data is None:
        config_data = load_config(path)
    val = config_data.get("step_length_meters")
    if val is None:
        val = config_data.get("steps", {}).get("step_length_meters", 0.75)
    return float(val)


def get_nav_tuning(config_data=None, path=None):
    """Return tunable outdoor turn-by-turn thresholds."""
    if config_data is None:
        config_data = load_config(path)
    arrival_m = float(config_data.get("arrival_radius_meters", 10.0))
    water_caution_m = float(config_data.get("water_caution_radius_meters", 25.0))
    turn_now_m = float(config_data.get("turn_now_distance_meters", 7.0))
    gps_max_acc_m = float(config_data.get("gps_max_accuracy_m", 25.0))
    gps_start_acc_m = float(config_data.get("gps_start_max_accuracy_m", max(30.0, gps_max_acc_m)))
    return {
        "arrival_radius_m": max(1.0, arrival_m),
        "water_caution_radius_m": max(1.0, water_caution_m),
        "turn_now_distance_m": max(1.0, turn_now_m),
        "gps_max_accuracy_m": max(1.0, gps_max_acc_m),
        "gps_start_max_accuracy_m": max(1.0, gps_start_acc_m),
    }

def get_gps_max_accuracy_m(config_data=None, path=None):
    """Return configured GPS accuracy limit for turn-by-turn cues (default 25.0 m)."""
    return get_nav_tuning(config_data=config_data, path=path)["gps_max_accuracy_m"]

def get_gps_start_max_accuracy_m(config_data=None, path=None):
    """Return configured GPS accuracy limit for starting a route (default 30.0 m)."""
    return get_nav_tuning(config_data=config_data, path=path)["gps_start_max_accuracy_m"]

def get_nav_only(config_data=None, path=None):
    """Return whether outdoor nav-only mode (no Gemini calls, Vosk command grammar) is enabled."""
    if config_data is None:
        config_data = load_config(path)
    return bool(config_data.get("nav_only", True))


def set_step_length(step_length_meters, path=None):
    step_length_meters = float(step_length_meters)
    if not (0.5 <= step_length_meters <= 1.0):
        raise ValueError(f"step_length_meters must be between 0.5 and 1.0, got {step_length_meters}")
    cfg = load_config(path)
    cfg["step_length_meters"] = step_length_meters
    if isinstance(cfg.get("steps"), dict):
        cfg["steps"]["step_length_meters"] = step_length_meters
    save_config(cfg, path)
    return cfg


def get_dataset_root(config_data=None, path=None):
    """Return resolved path to external training datasets folder."""
    if config_data is None:
        config_data = load_config(path)
    raw = str(config_data.get("dataset_root") or "../jarvis_datasets")
    if os.path.isabs(raw):
        return os.path.abspath(raw)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, raw))


def get_camera_url(config_data=None, path=None):
    """Return configured camera stream URL from config.json."""
    if config_data is None:
        config_data = load_config(path)
    return str(config_data.get("camera_url") or DEFAULT_CONFIG["camera_url"]).strip()


def get_show_window(config_data=None, path=None):
    """Return whether Jarvis View detection window should be shown by default."""
    if config_data is None:
        config_data = load_config(path)
    return bool(config_data.get("show_window", True))


def get_microphone(config_data=None, path=None):
    """Return configured input microphone index or name substring."""
    if config_data is None:
        config_data = load_config(path)
    mic = config_data.get("microphone", DEFAULT_CONFIG["microphone"])
    return mic


def get_wake_phrase(config_data=None, path=None):
    """Return configured wake phrase / openWakeWord model name."""
    if config_data is None:
        config_data = load_config(path)
    return str(config_data.get("wake_phrase") or DEFAULT_CONFIG["wake_phrase"]).strip()


def get_wake_model_path(config_data=None, path=None):
    """Return custom .onnx/.tflite wake model path from config.json, or '' if using bundled."""
    if config_data is None:
        config_data = load_config(path)
    raw = str(config_data.get("wake_model_path") or "").strip()
    if not raw:
        return ""
    if os.path.isabs(raw):
        return os.path.abspath(raw)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, raw))


def get_wake_fallback_enabled(config_data=None, path=None):
    """Return whether VoiceEngine should fall back to bundled wake_phrase if custom model fails."""
    if config_data is None:
        config_data = load_config(path)
    return bool(config_data.get("wake_fallback_to_bundled", True))


def get_wake_threshold(config_data=None, path=None):
    """Return openWakeWord detection threshold."""
    if config_data is None:
        config_data = load_config(path)
    return float(config_data.get("wake_threshold", DEFAULT_CONFIG["wake_threshold"]))


def get_vad_min_rms(config_data=None, path=None):
    """Return minimum absolute RMS floor for adaptive VAD."""
    if config_data is None:
        config_data = load_config(path)
    return float(config_data.get("vad_min_rms", DEFAULT_CONFIG["vad_min_rms"]))


def get_wake_engine(config_data=None, path=None):
    """Return selected wake engine: 'vosk' (default), 'porcupine', 'oww', or 'whisper'."""
    if config_data is None:
        config_data = load_config(path)
    raw = str(config_data.get("wake_engine") or DEFAULT_CONFIG["wake_engine"]).strip().lower()
    if raw in ("oww", "openwakeword"):
        return "oww"
    if raw in ("porcupine", "pvporcupine"):
        return "porcupine"
    if raw == "whisper":
        return "whisper"
    return "vosk"


def get_vosk_model_dir(config_data=None, path=None):
    """Return resolved directory for Vosk small English model."""
    if config_data is None:
        config_data = load_config(path)
    raw = str(config_data.get("vosk_model_dir") or DEFAULT_CONFIG["vosk_model_dir"]).strip()
    if os.path.isabs(raw):
        return os.path.abspath(raw)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(base_dir, raw))


def get_vosk_grammar(config_data=None, path=None):
    """Return Vosk grammar phrase list."""
    if config_data is None:
        config_data = load_config(path)
    gram = config_data.get("vosk_grammar")
    if isinstance(gram, list) and gram:
        return [str(x) for x in gram]
    return list(DEFAULT_CONFIG["vosk_grammar"])


def get_vosk_debounce_s(config_data=None, path=None):
    """Return Vosk trigger debounce window in seconds (default 1.5)."""
    if config_data is None:
        config_data = load_config(path)
    return float(config_data.get("vosk_debounce_s", DEFAULT_CONFIG["vosk_debounce_s"]))


def get_whisper_chunk_s(config_data=None, path=None):
    """Return Whisper fallback wake-spotting window in seconds (default 2.0)."""
    if config_data is None:
        config_data = load_config(path)
    return float(config_data.get("wake_whisper_chunk_s", DEFAULT_CONFIG["wake_whisper_chunk_s"]))


def get_wake_keyword(config_data=None, path=None):
    """Return built-in Porcupine keyword (default 'jarvis')."""
    if config_data is None:
        config_data = load_config(path)
    return str(config_data.get("wake_keyword") or DEFAULT_CONFIG["wake_keyword"]).strip().lower()


def get_picovoice_key(config_data=None, path=None):
    """Return Picovoice AccessKey from PICOVOICE_ACCESS_KEY env var or config.json picovoice_key."""
    env_key = str(os.environ.get("PICOVOICE_ACCESS_KEY") or "").strip()
    if env_key:
        return env_key
    if config_data is None:
        config_data = load_config(path)
    return str(config_data.get("picovoice_key") or "").strip()


def get_porcupine_sensitivity(config_data=None, path=None):
    """Return Porcupine detection sensitivity in [0.0, 1.0] (default 0.6)."""
    if config_data is None:
        config_data = load_config(path)
    val = float(config_data.get("porcupine_sensitivity", DEFAULT_CONFIG["porcupine_sensitivity"]))
    return max(0.0, min(1.0, val))


CAMPUSES = {
    "siddaganga_mutt": {
        "key": "siddaganga_mutt",
        "display_name": "Siddaganga Mutt",
        "osm_file": "siddaganga.osm",
        "destinations_file": "destinations.json",
        "graph_file": "campus_graph.json",
    },
    "college": {
        "key": "college",
        "display_name": "Siddaganga Institute of Technology",
        "osm_file": "college.osm",
        "destinations_file": "college_destinations.json",
        "graph_file": "college_graph.json",
    },
}

_CAMPUS_ALIASES = {
    "siddaganga_mutt": "siddaganga_mutt",
    "siddaganga mutt": "siddaganga_mutt",
    "mutt": "siddaganga_mutt",
    "siddaganga": "siddaganga_mutt",
    "college": "college",
    "sit": "college",
    "sit college": "college",
    "siddaganga institute of technology": "college",
}


def resolve_campus_name(raw_name):
    """Resolve user/CLI campus name to canonical key ('siddaganga_mutt' or 'college')."""
    norm = " ".join(str(raw_name or "").strip().lower().replace("-", "_").split())
    if not norm:
        return "siddaganga_mutt"
    if norm in _CAMPUS_ALIASES:
        return _CAMPUS_ALIASES[norm]
    norm_spaces = norm.replace("_", " ")
    if norm_spaces in _CAMPUS_ALIASES:
        return _CAMPUS_ALIASES[norm_spaces]
    raise ValueError(f"Unknown campus '{raw_name}'. Valid choices: siddaganga_mutt, college.")


def get_active_campus(config_data=None, path=None):
    """Return canonical active campus key from config (default 'siddaganga_mutt')."""
    if config_data is None:
        config_data = load_config(path)
    return resolve_campus_name(config_data.get("active_campus", "siddaganga_mutt"))


def set_active_campus(campus, path=None):
    """Validate and persist active_campus to config.json."""
    key = resolve_campus_name(campus)
    cfg = load_config(path)
    cfg["active_campus"] = key
    save_config(cfg, path)
    return cfg


def get_campus_files(campus=None, config_data=None, base_dir=None, path=None):
    """Return resolved OSM, destinations JSON, and graph JSON paths + display_name for campus."""
    key = resolve_campus_name(campus) if campus is not None else get_active_campus(config_data=config_data, path=path)
    spec = CAMPUSES[key]
    root = os.path.abspath(base_dir) if base_dir else os.path.dirname(os.path.abspath(__file__))
    return {
        "key": spec["key"],
        "display_name": spec["display_name"],
        "osm_file": os.path.join(root, spec["osm_file"]),
        "destinations_file": os.path.join(root, spec["destinations_file"]),
        "graph_file": os.path.join(root, spec["graph_file"]),
        "osm_rel": spec["osm_file"],
        "destinations_rel": spec["destinations_file"],
        "graph_rel": spec["graph_file"],
        # Teach-and-repeat routes recorded with tools/record_route.py
        "routes_dir": os.path.join(root, "routes", spec["key"]),
    }



# ---------------------------------------------------------------------------
# Device profile (laptop vs NVIDIA Jetson)
# ---------------------------------------------------------------------------

# Laptop defaults keep today's behaviour exactly.
DEFAULT_DEVICE_SETTINGS = {
    "name": "laptop",
    "yolo_imgsz": 416,
    "prefer_tensorrt": False,
    "depth_enabled": True,
    "depth_every_n_frames": 2,
    "whisper_enabled": True,
    "nav_only": None,  # None = use config.json "nav_only" (laptop behaviour unchanged)
}

# Jetson Nano (4 GB, shared CPU/GPU memory): TensorRT engines, lighter depth, Vosk instead of Whisper.
# Override any value with a "jetson" section in config.json.
DEFAULT_JETSON_SETTINGS = {
    "name": "jetson",
    "yolo_imgsz": 416,
    "prefer_tensorrt": True,
    "depth_enabled": True,
    "depth_every_n_frames": 4,
    "whisper_enabled": False,
    "nav_only": False,  # Jetson starts in vision mode: obstacle alerts + Gemini descriptions
}


# Present on Jetson boards and inside Jetson containers started with --runtime=nvidia
# (Docker hides /sys/firmware, so the device-tree model file is not visible there).
JETSON_MARKER_PATHS = (
    "/etc/nv_tegra_release",
    "/usr/lib/aarch64-linux-gnu/tegra",
    "/dev/nvhost-ctrl",
    "/dev/nvhost-ctrl-gpu",
)


def detect_jetson(model_paths=("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"),
                  release_path="/etc/nv_tegra_release", marker_paths=JETSON_MARKER_PATHS, machine=None):
    """True when running on an NVIDIA Jetson (also inside its Docker container)."""
    env = str(os.environ.get("JARVIS_DEVICE") or "").strip().lower()
    if env in ("jetson", "laptop", "pc"):
        return env == "jetson"
    for path in model_paths:
        try:
            with open(path, "rb") as f:
                if b"jetson" in f.read().lower():
                    return True
        except OSError:
            continue
    if release_path and os.path.exists(release_path):
        return True
    if machine is None:
        import platform

        machine = platform.machine()
    if str(machine).lower() in ("aarch64", "arm64"):
        return any(os.path.exists(p) for p in (marker_paths or ()))
    return False


def resolve_device_settings(config_data=None, force_jetson=None, path=None):
    """
    Return the device profile dict. force_jetson=True/False comes from --jetson/--no-jetson;
    None means auto-detect.
    """
    if config_data is None:
        config_data = load_config(path)
    is_jetson = detect_jetson() if force_jetson is None else bool(force_jetson)
    settings = dict(DEFAULT_JETSON_SETTINGS if is_jetson else DEFAULT_DEVICE_SETTINGS)
    if is_jetson:
        overrides = config_data.get("jetson") or {}
        if isinstance(overrides, dict):
            for key in ("yolo_imgsz", "depth_every_n_frames"):
                if key in overrides:
                    try:
                        settings[key] = max(1, int(overrides[key]))
                    except (TypeError, ValueError):
                        pass
            for key in ("prefer_tensorrt", "depth_enabled", "whisper_enabled", "nav_only"):
                if key in overrides:
                    settings[key] = bool(overrides[key])
    return settings
