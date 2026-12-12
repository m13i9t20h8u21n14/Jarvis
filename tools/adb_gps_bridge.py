"""
USB GPS bridge for Jarvis using `adb reverse tcp:<port> tcp:<port>` + Traccar Client.

Forwards phone HTTP POST GPS fixes from http://127.0.0.1:8081 over the USB cable
straight into gps_receiver.py -> latest_gps.json, with automatic disconnect recovery.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gps_receiver import (
    GPS_FILENAME,
    ensure_gps_receiver,
    get_current_location,
    is_port_accepting_local,
    sanitize_gps_file,
    start_gps_server,
)


DEFAULT_ADB_CANDIDATES = (
    r"C:\Users\Mithun T P\Downloads\platform-tools-latest-windows\platform-tools\adb.exe",
    r"D:\platform-tools\adb.exe",
    r"C:\platform-tools\adb.exe",
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Android", "Sdk", "platform-tools", "adb.exe"),
)


def resolve_adb_path(explicit_path=None):
    """Locate adb executable, preferring explicit path, Downloads platform-tools, then PATH."""
    if explicit_path:
        p = os.path.expanduser(explicit_path)
        if os.path.isfile(p):
            return os.path.abspath(p)
        which_explicit = shutil.which(explicit_path)
        if which_explicit:
            return os.path.abspath(which_explicit)
        raise FileNotFoundError(f"adb executable not found at '{explicit_path}'")

    for candidate in DEFAULT_ADB_CANDIDATES:
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)

    in_path = shutil.which("adb")
    if in_path:
        return os.path.abspath(in_path)

    raise FileNotFoundError(
        "Could not locate adb.exe. Pass --adb-path <path-to-adb.exe>."
    )


def parse_adb_devices(output_text):
    """Parse `adb devices` stdout into list of (serial, state) tuples."""
    devices = []
    for raw_line in (output_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            devices.append((parts[0], parts[1]))
    return devices


def list_connected_devices(adb_path, timeout=5.0):
    """Return list of online ('device') serials reported by `adb devices`."""
    res = subprocess.run(
        [adb_path, "devices"],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or res.stdout.strip() or f"adb devices failed ({res.returncode})")
    return [serial for serial, state in parse_adb_devices(res.stdout) if state == "device"]


def select_target_device(online_serials, requested_serial=None):
    """Pick matching device serial from online list, or None if unavailable."""
    if not online_serials:
        return None
    if requested_serial:
        return requested_serial if requested_serial in online_serials else None
    return online_serials[0]


def ensure_adb_reverse(adb_path, serial, port=8081, timeout=5.0):
    """Apply `adb -s <serial> reverse tcp:<port> tcp:<port>`."""
    cmd = [adb_path]
    if serial:
        cmd.extend(["-s", serial])
    spec = f"tcp:{int(port)}"
    cmd.extend(["reverse", spec, spec])
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        err = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        raise RuntimeError(f"adb reverse failed: {err}")
    return True


def check_phone_clock_skew(adb_path, serial, max_skew_sec=5.0, timeout=5.0):
    """
    Compare phone UTC epoch (`adb shell date +%s`) against laptop time.time().
    Prints difference and emits a warning if |delta| > max_skew_sec.
    Returns signed delta (phone_epoch - laptop_epoch) or None on error.
    """
    cmd = [adb_path]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(["shell", "date", "+%s"])
    t0 = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:
        print(f"[ADB Bridge WARNING] Could not read phone clock: {exc}", flush=True)
        return None
    t1 = time.time()
    if res.returncode != 0:
        print(
            f"[ADB Bridge WARNING] Phone clock check failed ({res.stderr.strip() or res.stdout.strip()}).",
            flush=True,
        )
        return None
    raw = (res.stdout or "").strip().splitlines()
    try:
        phone_epoch = float(raw[-1].strip())
    except Exception:
        print(f"[ADB Bridge WARNING] Unparseable phone clock output: {res.stdout!r}", flush=True)
        return None

    laptop_epoch = 0.5 * (t0 + t1)
    delta_s = phone_epoch - laptop_epoch
    print(f"[ADB Bridge] Clock difference (phone - laptop): {delta_s:+.2f}s", flush=True)
    if abs(delta_s) > float(max_skew_sec):
        print(
            f"[ADB Bridge WARNING] Phone clock skew is {abs(delta_s):.2f}s (> {float(max_skew_sec):.1f}s)! "
            "Enable 'Set time automatically' on phone or fix age checks may reject live/future fixes.",
            flush=True,
        )
    return delta_s


def adb_start_server(adb_path, timeout=20.0):
    """Start the adb background server once (the first `adb devices` can otherwise time out)."""
    try:
        subprocess.run([adb_path, "start-server"], capture_output=True, text=True, timeout=timeout)
        return True
    except Exception as exc:
        print(f"[ADB] Could not start adb server: {exc}", flush=True)
        return False


class AdbReverseKeeper:
    """Keep `adb reverse tcp:<port> tcp:<port>` alive without false 'disconnected' alarms.

    - adb commands get a generous timeout (Windows adb is often slow).
    - A disconnect is only declared after FAILURES_BEFORE_DISCONNECT failed checks in a row.
    - When connected, the phone is re-checked every CONNECTED_CHECK_SEC (not every 2 s).
    - The reverse rule is re-applied whenever the phone (re)appears.
    """

    ADB_TIMEOUT_SEC = 15.0
    FAILURES_BEFORE_DISCONNECT = 3
    CONNECTED_CHECK_SEC = 5.0
    DISCONNECTED_CHECK_SEC = 2.0

    def __init__(self, adb_path, port=8081, device=None, log=print,
                 list_devices_fn=None, reverse_fn=None, skew_fn=None):
        self.adb_path = adb_path
        self.port = int(port)
        self.device = device
        self.log = log
        self.list_devices_fn = list_devices_fn or self._default_list_devices
        self.reverse_fn = reverse_fn or self._default_reverse
        self.skew_fn = skew_fn or (lambda serial: check_phone_clock_skew(adb_path, serial))
        self.connected = False
        self.active_serial = None
        self.fail_streak = 0
        self.last_check = None
        self._warned_disconnected = False

    def _default_list_devices(self):
        # Look the helpers up at call time so tests can patch them; older fakes may not take timeout=.
        try:
            return list_connected_devices(self.adb_path, timeout=self.ADB_TIMEOUT_SEC)
        except TypeError:
            return list_connected_devices(self.adb_path)

    def _default_reverse(self, serial):
        try:
            return ensure_adb_reverse(self.adb_path, serial, port=self.port, timeout=self.ADB_TIMEOUT_SEC)
        except TypeError:
            return ensure_adb_reverse(self.adb_path, serial, port=self.port)

    def due(self, now):
        if self.last_check is None:
            return True
        interval = self.CONNECTED_CHECK_SEC if self.connected else self.DISCONNECTED_CHECK_SEC
        return (now - self.last_check) >= interval

    def _register_failure(self, why):
        self.fail_streak += 1
        if self.connected and self.fail_streak < self.FAILURES_BEFORE_DISCONNECT:
            return  # one slow/failed adb call is not a disconnect
        if self.connected or not self._warned_disconnected:
            self.log(f"[ADB Bridge WARNING] Phone not reachable over USB ({why}). Retrying...")
            self._warned_disconnected = True
        self.connected = False
        self.active_serial = None

    def check(self, now=None):
        """Run one connection check if due. Returns True while the reverse tunnel is believed active."""
        now = time.monotonic() if now is None else float(now)
        if not self.due(now):
            return self.connected
        self.last_check = now
        try:
            online = self.list_devices_fn()
        except Exception as exc:
            self._register_failure(f"adb error: {exc}")
            return self.connected
        chosen = select_target_device(online, requested_serial=self.device)
        if not chosen:
            self._register_failure(f"{self.device or 'no Android device'} online")
            return self.connected
        self.fail_streak = 0
        if self.connected and chosen == self.active_serial:
            return True
        try:
            self.reverse_fn(chosen)
        except Exception as exc:
            self._register_failure(str(exc))
            return self.connected
        self.connected = True
        self.active_serial = chosen
        self._warned_disconnected = False
        self.log(f"[ADB Bridge] Connected '{chosen}' and applied `adb reverse tcp:{self.port} tcp:{self.port}`.")
        try:
            self.skew_fn(chosen)
        except Exception:
            pass
        return True


def start_adb_reverse_keeper_thread(port=8081, adb_path=None, device=None, log=print):
    """Background thread keeping `adb reverse` alive (used by assistant.py when no bridge is running).
    Returns the keeper, or None if adb is not installed."""
    import threading

    try:
        resolved = resolve_adb_path(adb_path)
    except FileNotFoundError:
        log("[ADB] adb not found - skipping automatic USB GPS tunnel (run tools/adb_gps_bridge.py).")
        return None
    adb_start_server(resolved)
    keeper = AdbReverseKeeper(resolved, port=port, device=device, log=log)

    def _loop():
        while True:
            try:
                keeper.check()
            except Exception as exc:  # never let the keeper crash Jarvis
                log(f"[ADB] keeper error: {exc}")
            time.sleep(1.0)

    threading.Thread(target=_loop, name="adb-reverse-keeper", daemon=True).start()
    return keeper


def run_usb_bridge(
    adb_path=None,
    device=None,
    port=8081,
    filename=GPS_FILENAME,
    poll_interval=0.2,
    retry_interval=2.0,
    max_fixes=0,
    timeout_sec=0.0,
    verbose=False,
):
    """
    Maintain `adb reverse tcp:<port> tcp:<port>` across USB disconnects and stream each new fix
    received via gps_receiver.py -> latest_gps.json. Returns list of captured fix dicts.
    """
    resolved_adb = resolve_adb_path(adb_path)
    print(f"[ADB Bridge] Using adb: {resolved_adb}")

    sanitize_gps_file(filename=filename)
    server, started_here = ensure_gps_receiver(port=port, filename=filename)
    if started_here:
        print(f"[ADB Bridge] Started gps_receiver.py on http://127.0.0.1:{port} -> '{filename}'")
    else:
        print(f"[ADB Bridge] Confirmed active gps_receiver on port {port} -> monitoring '{filename}'")

    print(
        f"[ADB Bridge] Traccar Client USB target: http://127.0.0.1:{port} "
        "(1s interval, High accuracy, distance=0, angle=0; keep screen awake)."
    )

    captured = []
    seen_key = None
    existing = get_current_location(filename=filename)
    if existing is not None:
        seen_key = (existing.fix.get("received_at"), existing.fix.get("phone_time"))

    adb_start_server(resolved_adb)
    keeper = AdbReverseKeeper(resolved_adb, port=port, device=device,
                              log=lambda msg: print(msg, flush=True))
    keeper.DISCONNECTED_CHECK_SEC = max(0.05, float(retry_interval))
    start_t = time.monotonic()
    last_summary = time.monotonic()
    summary_count = 0
    total_fixes = 0
    last_fix_line = None

    try:
        while True:
            now_m = time.monotonic()
            if timeout_sec and (now_m - start_t) >= float(timeout_sec):
                break

            keeper.check(now_m)

            res = get_current_location(filename=filename)
            if res is not None:
                fix_key = (res.fix.get("received_at"), res.fix.get("phone_time"))
                if fix_key != seen_key:
                    seen_key = fix_key
                    total_fixes += 1
                    idx = total_fixes
                    acc_v = res.fix.get("accuracy")
                    acc_txt = f"{float(acc_v):.1f}m" if acc_v is not None else "?"
                    last_fix_line = (
                        f"lat={res.fix['lat']:.7f} lon={res.fix['lon']:.7f} acc={acc_txt} "
                        f"age={res.age:.2f}s speed={res.fix.get('speed')}"
                    )
                    tag = "  <-- OLD saved fix (Traccar backlog)" if res.age > 30.0 else ""
                    summary_count += 1
                    if idx <= 5 or verbose:
                        print(f"[USB Fix #{idx:02d}] {last_fix_line}{tag}", flush=True)
                    captured.append({"fix": dict(res.fix), "age": float(res.age)})
                    if max_fixes and len(captured) >= int(max_fixes):
                        break
                    if not max_fixes and len(captured) > 500:
                        del captured[:-100]  # long runs: don't keep every fix in memory

            if not verbose and last_fix_line and (now_m - last_summary) >= 10.0:
                print(f"[USB GPS] {summary_count} new fixes in last {now_m - last_summary:.0f}s | latest: {last_fix_line}",
                      flush=True)
                last_summary = now_m
                summary_count = 0

            time.sleep(max(0.1, float(poll_interval)))
    except KeyboardInterrupt:
        print("\n[ADB Bridge] Stopped by user.")
    finally:
        if server is not None:
            server.shutdown()

    return captured


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Forward phone GPS over USB via `adb reverse` + Traccar Client into gps_receiver.py"
    )
    parser.add_argument("--adb-path", default=None, help="Path to adb.exe (defaults to Downloads platform-tools or PATH)")
    parser.add_argument("--device", default=None, help="Specific ADB device serial number")
    parser.add_argument("--port", type=int, default=8081, help="Local and phone reversed TCP port (default 8081)")
    parser.add_argument("--filename", default=GPS_FILENAME, help="Path to latest_gps.json (default latest_gps.json)")
    parser.add_argument("--poll-interval", type=float, default=0.2, help="Seconds between latest_gps.json checks")
    parser.add_argument("--retry-interval", type=float, default=2.0, help="Seconds between USB/adb reverse checks")
    parser.add_argument("--max-fixes", type=int, default=0, help="Stop after N new fixes (0 = run continuously)")
    parser.add_argument("--timeout", type=float, default=0.0, help="Stop after N seconds (0 = unlimited)")
    parser.add_argument("--verbose", action="store_true", help="Print every received fix (default: summary every 10 s)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    run_usb_bridge(
        adb_path=args.adb_path,
        device=args.device,
        port=args.port,
        filename=args.filename,
        poll_interval=args.poll_interval,
        retry_interval=args.retry_interval,
        max_fixes=args.max_fixes,
        timeout_sec=args.timeout,
        verbose=args.verbose,
    )
