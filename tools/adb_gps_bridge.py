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

from gps_receiver import GPS_FILENAME, get_current_location, sanitize_gps_file, start_gps_server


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


def is_port_accepting_local(port, host="127.0.0.1", timeout=0.4):
    """Return True if a local server is already listening on host:port."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect((host, int(port)))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def ensure_gps_receiver(port=8081, filename=GPS_FILENAME):
    """
    Start gps_receiver.py on `port`, or confirm an existing receiver is already running there.
    Returns (server_or_none, started_here_bool).
    """
    try:
        server = start_gps_server(port=int(port), filename=filename, print_urls=False)
        return server, True
    except OSError:
        if is_port_accepting_local(port):
            return None, False
        raise


def run_usb_bridge(
    adb_path=None,
    device=None,
    port=8081,
    filename=GPS_FILENAME,
    poll_interval=0.2,
    retry_interval=2.0,
    max_fixes=0,
    timeout_sec=0.0,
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

    reverse_active = False
    active_serial = None
    last_usb_check = 0.0
    warned_disconnected = False
    start_t = time.monotonic()

    try:
        while True:
            now_m = time.monotonic()
            if timeout_sec and (now_m - start_t) >= float(timeout_sec):
                break

            if (now_m - last_usb_check) >= (retry_interval if not reverse_active else max(2.0, retry_interval)):
                last_usb_check = now_m
                try:
                    online = list_connected_devices(resolved_adb)
                    chosen = select_target_device(online, requested_serial=device)
                    if not chosen:
                        if reverse_active or not warned_disconnected:
                            target_desc = device or "any Android device"
                            print(
                                f"[ADB Bridge WARNING] USB disconnected ({target_desc} not online). "
                                "Retrying...",
                                flush=True,
                            )
                        reverse_active = False
                        active_serial = None
                        warned_disconnected = True
                    elif (not reverse_active) or (chosen != active_serial):
                        ensure_adb_reverse(resolved_adb, chosen, port=port)
                        reverse_active = True
                        active_serial = chosen
                        warned_disconnected = False
                        print(
                            f"[ADB Bridge] Connected '{chosen}' and applied "
                            f"`adb reverse tcp:{port} tcp:{port}`.",
                            flush=True,
                        )
                        check_phone_clock_skew(resolved_adb, chosen)
                except Exception as exc:
                    if reverse_active or not warned_disconnected:
                        print(f"[ADB Bridge WARNING] ADB connection issue ({exc}). Retrying...", flush=True)
                    reverse_active = False
                    active_serial = None
                    warned_disconnected = True

            res = get_current_location(filename=filename)
            if res is not None:
                fix_key = (res.fix.get("received_at"), res.fix.get("phone_time"))
                if fix_key != seen_key:
                    seen_key = fix_key
                    idx = len(captured) + 1
                    print(
                        f"[USB Fix #{idx:02d}] lat={res.fix['lat']:.7f} lon={res.fix['lon']:.7f} "
                        f"acc={res.fix['accuracy']:.1f}m age={res.age:.2f}s "
                        f"speed={res.fix.get('speed')} phone_time={res.fix.get('phone_time')}",
                        flush=True,
                    )
                    captured.append({"fix": dict(res.fix), "age": float(res.age)})
                    if max_fixes and len(captured) >= int(max_fixes):
                        break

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
    )
