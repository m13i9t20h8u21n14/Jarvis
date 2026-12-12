# Phone GPS Integration for Jarvis

Jarvis receives real-time phone GPS telemetry via HTTP and stores the latest fix in `latest_gps.json` (served on port `8081` by `gps_receiver.py`).

---

## USB GPS Mode (`adb reverse` + Traccar Client)

Use USB mode whenever Wi-Fi/hotspot tethering is blocked by captive portals, AP isolation, or Windows Firewall, or when walking with the phone plugged into the laptop over USB. Because Android 12+ redacts coordinates in `adb shell dumpsys location`, this bridge forwards Traccar Client's full-precision GPS directly over the USB tunnel.

### 1. Phone Setup (Traccar Client)

Open **Traccar Client** on your Android phone and configure:

- **Server URL:** `http://127.0.0.1:8081`
- **Frequency / Interval:** `1` (1 second)
- **Location accuracy:** `High` (or `Highest`)
- **Distance filter:** `0`
- **Angle filter:** `0`

### 2. Android Power & Screen Settings

- **Disable battery optimization for Traccar Client:**
  Go to *Settings -> Apps -> Traccar Client -> Battery* and set it to **Unrestricted** (otherwise Android throttles 1 s background fixes after ~1–2 minutes).
- **Keep the screen awake while navigating:**
  In *Settings -> Developer options*, enable **Stay awake** (keeps screen on while charging over USB), or keep Traccar / Google Maps open in the foreground so GNSS stays active at 1 Hz.

### 3. Laptop Setup & Launch

1. Enable **USB debugging** on the phone and connect the USB cable (`adb devices` should list `<serial>   device`).
2. Start the USB bridge (starts or attaches to `gps_receiver.py` on port `8081` and applies `adb reverse tcp:8081 tcp:8081`):
   ```powershell
   python tools/adb_gps_bridge.py
   ```
   Optional flags:
   - `--adb-path "C:\Users\Mithun T P\Downloads\platform-tools-latest-windows\platform-tools\adb.exe"`
   - `--device <serial>` (when multiple Android devices are attached)
   - `--max-fixes 10` (capture 10 fixes and exit)
3. Turn **Service status ON** inside Traccar Client on the phone.
4. If the USB cable disconnects briefly, `tools/adb_gps_bridge.py` warns and automatically re-applies `adb reverse tcp:8081 tcp:8081` when the phone reconnects. One slow `adb` reply is not treated as a disconnect (3 failed checks in a row are needed).

> **Forgot the bridge?** `assistant.py` now starts the GPS receiver **and** keeps the USB tunnel (`adb reverse`) alive by itself when no bridge is running, so GPS still reaches Jarvis. The bridge is still handy as a live GPS monitor.

### 4. "Waiting for GPS" although the phone shows a good fix?

Read the `[GPS Reject]` line in the Jarvis window - it says why, for example:

- `fix is OLD (610s) - phone is uploading saved locations (Traccar backlog)`: Traccar stored locations while nothing was listening on port 8081 and is now uploading them, oldest first. Wait until fixes are less than 2 s old (preflight tells you), or turn **off "Offline buffering"** in Traccar's advanced settings. Start the bridge/Jarvis **before** turning Traccar on.
- `accuracy 40.0 m is worse than the 30 m limit`: move to open sky (indoors you only get Wi-Fi positions).
- `fix is ... in the FUTURE` / clock warnings: turn on *Set time automatically* on the phone.

### 5. Campus graph & recorded footpaths

`campus_graph.json` / `college_graph.json` are generated automatically when missing. Rebuild them with
`python tools/export_campus_graph.py --campus siddaganga_mutt` (footpaths recorded with
`tools/record_path.py` are kept). Most walkways inside the Mutt are **not** in OpenStreetMap yet
(58 roads but only 3 footpaths), so recording the paths a blind user really walks is the biggest
accuracy improvement you can make.

---

### 6. Recorded routes ("teach and repeat") - most accurate
The map only has the main roads, so map routes can be long detours. Instead, a sighted
helper walks each route **once** and Jarvis then guides the user along that exact path.

**Record (helper, with GPS working exactly as for navigation):**
```
python tools/record_route.py --to "rice mill" --from "main gate"
```
1. Stand at the start under open sky. Recording begins at the first fix under 20 m accuracy.
2. Walk to the destination at normal pace, on the path the user should take.
3. Type a landmark + ENTER to mark it where you stand (`notice board`, `big tree`, `steps down`).
   `undo` removes the last one. Empty ENTER shows status.
4. At the destination entrance type `done` + ENTER (or Ctrl+C). The tool prints the length,
   the turns it found and the landmarks. `cancel` quits without saving.

**Use:** just say "Jarvis, take me to rice mill" near the recorded path. The console shows
`[Nav] Following recorded route Main Gate -> Rice Mill`. Rules:
- Used when the user is within **25 m** of the recorded path (start or anywhere along it).
  Farther away, Jarvis uses the map route as before.
- Works **both ways**: "take me to main gate" from the rice mill follows it in reverse
  (needs `--from` to be a known place, or start within 30 m of one).
- Drifting off it gives "Recalculating." and rejoins the recorded path.
- Landmarks are announced ("Passing the notice board on your left") and used in turn cues
  ("turn left after the notice board"). Start Jarvis once with internet after recording so the
  landmark phrases are cached in the normal voice (otherwise the backup voice speaks them).
- Desk test: `python tools/virtual_walk.py --start "main gate"` uses recorded routes too
  (add `--no-recorded-routes` for map only).
- `python tools/record_route.py --list` shows recorded routes. Recording the same pair again
  replaces it (the old file is kept as `.bak`). Files live in `routes/<campus>/` and are not
  uploaded to GitHub (they are location history) - copy that folder to back them up.

## Voice-Command Cheat Sheet (Offline Navigation Mode)

Say **`"Jarvis"`** (wait for the beep), then speak one of the verified phrases below (`"take me to <place>"`, `"go to <place>"`, or `"navigate to <place>"`).

### Control & Confirmation Commands

| Say | What Jarvis Does |
|---|---|
| **`where am i`** | Announces your nearest landmark and distance in steps. |
| **`how far`** | Announces remaining steps to the active destination. |
| **`repeat`** | Repeats the last spoken navigation cue. |
| **`stop navigation`** | Cancels the current route. |
| **`list places`** | Reads out all 14 campus destinations. |
| **`yes`** / **`no`** | Replies to `"Did you mean <place>? Say yes or no."` (`no` prompts you to say the place name again; **Kalyani** always asks to confirm). |

### Verified Phrases Per Destination (WAV-Tested Against Current Vosk Grammar)

| Destination | Exact Phrases Passing WAV Test Now |
|---|---|
| **City Central Library** | `take me to city central library` |
| **Dining Hall** | `take me to bo jonah charlotte`, `take me to food hall`, `take me to dining` |
| **Shivakumar Swamiji Gadduge** | `take me to shave kumar swami jeeves doggie`, `take me to shiva kumar swami` |
| **Blind School** | `take me to blind school` |
| **Shri Atavi Shivayogi Gadduge** | `take me to ottawa chavez yogi gaddafi boogie`, `take me to ottawa yogi gaddafi` |
| **High School** | `take me to high school`, `take me to sydney high school` |
| **Post Office** | `take me to post office` |
| **Samudaya Bhavana** | `take me to somalia havana`, `take me to community hall` |
| **Guest House** | `take me to bushel guest house`, `take me to guest lodge` |
| **Kalyana Mantapa** | `take me to kalyan manta`, `take me to wedding hall`, `take me to function hall` |
| **Exhibition Center** | `take me to exhibition centre` |
| **Rice Mill** | `take me to rice mill` |
| **Kalyani** *(always confirms yes/no)* | `take me to galliani`, `take me to pond`, `take me to water tank` |
| **Main Gate** | `take me to main gate` |

---

## Virtual Walk Tester (Desk Navigation with Live Audio)

Test turn-by-turn navigation from your desk through the real GPS receiver, `TurnByTurnNavigator`, `tts_cache/` audio, and alignment beeps (no phone GPS or camera/YOLO needed):

```powershell
# Default: start at Main Gate, keyboard heading (arrows)
python tools/virtual_walk.py

# Test phone compass orientation by turning in your chair (IP Webcam sensors enabled)
python tools/virtual_walk.py --heading phone --camera http://192.0.0.4:8080/video

# Start from another building/coordinate and add 3 m GPS jitter
python tools/virtual_walk.py --start "Dining Hall" --noise-m 3
```

### Controls & Commands

- **Map window focused:**
  - `Up` or `W` — take one `0.75 m` step forward; **hold** to walk at `1.2 m/s`.
  - `Left` / `Right` (or `A` / `D`) — rotate heading by `15°` (only in `--heading keyboard` mode).
  - `Q` or `Esc` — quit.
- **Commands:** type in the terminal (`take me to library`, `where am i`, `how far`, `yes`, `no`, `stop navigation`, `list places`, `quit`) **or** speak `"Jarvis"` + command over your mic/headset (`--no-mic` disables mic input).
- **No-camera mode for full `assistant.py`:** `python assistant.py --no-camera` runs real voice + GPS navigation without camera/YOLO/depth models.

---

## College Campus Cheat Sheet (`--campus college`)

Launch Jarvis or the virtual walk tester on **Siddaganga Institute of Technology** (`college.osm` / `college_destinations.json` / `college_graph.json`):

```powershell
python assistant.py --campus college --nav-only
python tools/virtual_walk.py --campus college
```

Say **`"Jarvis"`** (wait for the beep), then use `"take me to <place>"`, `"go to <place>"`, or `"navigate to <place>"` (plus `"where am i"`, `"how far"`, `"repeat"`, `"stop navigation"`, `"list places"`):

| Destination (19) | In-Vocab Voice Phrases (Zero OOV) |
|---|---|
| **Golden Jubilee Building** | `take me to golden jubilee building`, `take me to jubilee building` |
| **Bio Technology Block** | `take me to bio technology block`, `take me to biotech block` |
| **Administration Block** | `take me to administration block`, `take me to admin block` |
| **Computer Science Building** | `take me to computer science building`, `take me to cs block` |
| **Birla Auditorium** | `take me to birla auditorium`, `take me to auditorium` |
| **KC Library** | `take me to kc library`, `take me to library` |
| **Chemistry Block** | `take me to chemistry block` |
| **Media Centre** | `take me to media centre`, `take me to media` |
| **Civil Block** | `take me to civil block` |
| **Electronics Block** | `take me to electronics block`, `take me to electronics and communication` |
| **Amenities Block** | `take me to amenities block`, `take me to amenities` |
| **Bio Centre** | `take me to bio centre` |
| **Electrical Block** | `take me to electrical block` |
| **Workshop** | `take me to workshop` |
| **Bio Plant** | `take me to bio plant` |
| **College Canteen** | `take me to college canteen`, `take me to canteen` |
| **Stadium** | `take me to stadium`, `take me to college stadium` |
| **Health Centre** | `take me to health centre`, `take me to clinic` |
| **Main Gate** | `take me to main gate`, `take me to college gate` |

### Adding Missing Entrances & Walking Paths on Campus

- **Mark a building entrance (averages 10 s of GPS fixes under 15 m):**
  ```powershell
  python tools/mark_place.py "KC Library" "library, college library" --campus college
  python tools/mark_place.py list --campus college
  python tools/mark_place.py remove "Custom Place" --campus college
  ```
- **Record a missing footpath while walking and stitch it onto `college_graph.json`:**
  ```powershell
  python tools/record_path.py --campus college --name "Library Shortcut"
  ```
