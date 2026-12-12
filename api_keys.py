"""
Runtime API key loader for Jarvis using environment variables or a local .env file.
Uses only Python standard library modules (no extra dependencies).
"""

import os
from pathlib import Path


DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"

_PLACEHOLDER_VALUES = frozenset({
    "",
    "paste-your-new-key-here",
    "your-key-here",
    "your-api-key-here",
    "removed_key",
})


def _clean_env_value(raw_value):
    val = str(raw_value or "").strip()
    if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
        val = val[1:-1].strip()
    if not val or val.lower() in _PLACEHOLDER_VALUES:
        return None
    return val


def read_dotenv_file(env_path=None):
    """Parse key=value pairs from a local .env file without external packages."""
    target = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
    if not target.is_file():
        return {}

    parsed = {}
    with open(target, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            if key:
                parsed[key] = _clean_env_value(val)
    return parsed


def get_gemini_api_key(env_path=None):
    """
    Return the Gemini API key from the GEMINI_API_KEY environment variable or local .env file.
    Returns None if unset or still set to a placeholder value.
    """
    env_val = _clean_env_value(os.environ.get("GEMINI_API_KEY"))
    if env_val:
        return env_val

    dotenv_vals = read_dotenv_file(env_path=env_path)
    return dotenv_vals.get("GEMINI_API_KEY")
