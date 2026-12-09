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
4. If the USB cable disconnects briefly, `tools/adb_gps_bridge.py` warns and automatically re-applies `adb reverse tcp:8081 tcp:8081` when the phone reconnects.

---

## Voice-Command Cheat Sheet (Offline Navigation Mode)

Say **`"Jarvis"`** (wait for the beep), then speak one of the commands below using `"take me to <place>"`, `"go to <place>"`, or `"navigate to <place>"`.

### Control & Confirmation Commands

| Say | What Jarvis Does |
|---|---|
| **`where am i`** | Announces your nearest landmark and distance in steps. |
| **`how far`** | Announces remaining steps to the active destination. |
| **`repeat`** | Repeats the last spoken navigation cue. |
| **`stop navigation`** | Cancels the current route. |
| **`list places`** | Reads out all 14 campus destinations. |
| **`yes`** / **`no`** | Replies to `"Did you mean <place>? Say yes or no."` (`no` prompts you to say the place name again; **Kalyani** always asks to confirm). |

### Easiest Phrases Per Destination

| Destination | Easiest Reliable Phrases |
|---|---|
| **City Central Library** | `take me to library`, `take me to central library` |
| **Dining Hall** | `take me to dining hall`, `take me to food hall` *(or `dining`)* |
| **Shivakumar Swamiji Gadduge** | `take me to shiva kumar`, `take me to main good egg` *(or `shiva kumar swami ji`)* |
| **Blind School** | `take me to blind school`, `take me to visual school` |
| **Shri Atavi Shivayogi Gadduge** | `take me to at a vee`, `take me to at a vee gaddy gay` |
| **High School** | `take me to high school`, `take me to residential high school` |
| **Post Office** | `take me to post office`, `take me to india post` |
| **Samudaya Bhavana** | `take me to community hall`, `take me to bhavan` |
| **Guest House** | `take me to guest house`, `take me to guest lodge` |
| **Kalyana Mantapa** | `take me to wedding hall`, `take me to function hall` *(or `marriage hall`)* |
| **Exhibition Center** | `take me to exhibition center`, `take me to museum` |
| **Rice Mill** | `take me to rice mill`, `take me to mill` |
| **Kalyani** *(always confirms yes/no)* | `take me to pond`, `take me to water tank` |
| **Main Gate** | `take me to main gate`, `take me to gate` |
