import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

from api_keys import get_gemini_api_key, read_dotenv_file
import assistant


_SECRET_PATTERNS = (
    ("Gemini AQ key", re.compile(r"AQ\.[A-Za-z0-9._-]{20,}")),
    ("Google AIza key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("Old Roboflow key", re.compile(r"OTkQJq[A-Za-z0-9]{10,}")),
    ("Hardcoded api_key literal", re.compile(r"""api_key\s*=\s*["'][^"']+["']""")),
)


def test_get_gemini_api_key_from_env_and_dotenv_and_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    missing_env = tmp_path / ".env"
    assert get_gemini_api_key(env_path=missing_env) is None

    # Placeholder value must return None
    missing_env.write_text("GEMINI_API_KEY=paste-your-new-key-here\n", encoding="utf-8")
    assert get_gemini_api_key(env_path=missing_env) is None

    # Valid .env value with comments and quotes loads cleanly
    missing_env.write_text(
        "# local secret\nexport GEMINI_API_KEY='real-dotenv-key-123'\n",
        encoding="utf-8",
    )
    assert read_dotenv_file(missing_env)["GEMINI_API_KEY"] == "real-dotenv-key-123"
    assert get_gemini_api_key(env_path=missing_env) == "real-dotenv-key-123"

    # Environment variable takes precedence over .env
    monkeypatch.setenv("GEMINI_API_KEY", "env-override-key-456")
    assert get_gemini_api_key(env_path=missing_env) == "env-override-key-456"


def test_ask_gemini_without_key_speaks_notice_and_nav_only_works(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    spoken = []
    with mock.patch.object(assistant, "get_gemini_api_key", return_value=None), \
         mock.patch.object(assistant, "speak", side_effect=lambda msg, **kw: spoken.append((msg, kw))):
        assistant.ask_gemini("what is ahead?", str(tmp_path / "missing.jpg"))

    assert spoken == [("Gemini key not set.", {"allow_network": False})]
    assert "Gemini key not set." in set(assistant.build_alert_vocabulary(assistant.APP_CONFIG))

    # Nav-only mode must still operate cleanly without a Gemini key
    class StubNav:
        pending_confirmation = None
        unmatched_log_path = str(tmp_path / "unmatched.csv")

        def handle_command(self, text, **_kw):
            return True, ["Navigation stopped."]

    target, msgs = assistant.route_user_command("stop navigation", StubNav(), nav_only=True)
    assert target == "nav" and msgs == ["Navigation stopped."]


def test_no_hardcoded_api_keys_in_tracked_files():
    res = subprocess.run(
        ["git", "ls-files"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    assert tracked, "git ls-files returned empty"
    assert ".env" not in tracked
    assert ".env.example" in tracked

    findings = []
    self_rel = os.path.normpath("tests/test_api_keys.py")
    for rel_path in tracked:
        norm_rel = os.path.normpath(rel_path)
        if norm_rel == self_rel:
            continue
        full = PROJECT_ROOT / norm_rel
        if not full.is_file():
            continue
        try:
            content = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, rx in _SECRET_PATTERNS:
            for match in rx.finditer(content):
                findings.append(f"{rel_path}: {label} ({match.group(0)[:12]}...)")

    assert not findings, f"Hardcoded API keys found in tracked files: {findings}"
