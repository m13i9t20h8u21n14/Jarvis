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
    "current_mode": "outdoor",
    "debug_depth": False,
    "debug_stairs": False,
    "step_length_meters": 0.75,
    "dataset_root": "../jarvis_datasets",
    "camera_url": "http://172.19.69.26:8080/video",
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

