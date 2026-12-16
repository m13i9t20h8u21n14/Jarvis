# Running Jarvis on the Jetson Nano

The same code runs on the laptop and on the Jetson. On a Jetson, Jarvis switches to the
**Jetson profile** automatically (or force it with `--jetson`):

| | Laptop | Jetson |
|---|---|---|
| YOLO | `.pt` files | TensorRT `.engine` files when present (much faster) |
| Depth / stairs / free space | every 2nd frame | every 4th frame, and only if the depth library is installed |
| Speech | Whisper + Vosk | Vosk only: fixed commands + free speech for Gemini questions |
| Gemini | `google-genai` package | direct HTTPS call (Python 3.8 cannot install `google-genai`) |

Change Jetson values in `config.json` under `"jetson"` (`yolo_imgsz`, `depth_enabled`,
`depth_every_n_frames`, `whisper_enabled`, `prefer_tensorrt`). The startup log shows the profile:
`[Device] Profile: jetson | YOLO 416px TensorRT | depth every 4 frames | speech: Vosk only | CUDA: True`

## 1. Get into the container

```
sudo docker start -ai jarvis
cd /jarvis
```
(`~/jarvis` on the Jetson is the same folder as `/jarvis` inside the container.)

## 2. Update the code

On the Jetson **outside** the container (normal terminal):
```
cd ~/jarvis
git pull origin phone-nav
```

## 3. Copy the files that are not on GitHub (from the laptop)

In **PowerShell on the laptop**, Jetson on the same Wi-Fi or USB (`192.168.55.1` over USB;
otherwise use the Jetson's Wi-Fi IP from `hostname -I`):
```
cd "C:\Users\Mithun T P\Desktop\New folder\jarvis\Jarvis"
scp yolov8n.pt .env vikas@192.168.55.1:~/jarvis/
ssh vikas@192.168.55.1 "mkdir -p ~/jarvis/runs/detect/train-6/weights"
scp runs\detect\train-6\weights\best.pt vikas@192.168.55.1:~/jarvis/runs/detect/train-6/weights/
scp -r tts_cache vikas@192.168.55.1:~/jarvis/
scp -r routes vikas@192.168.55.1:~/jarvis/
```
The Vosk model downloads by itself on first start (needs internet). `tts_cache` is optional:
without it Jarvis creates the voice files on first start with internet (slower first start).

## 4. Optional extras (inside the container)

```
pip install "osmnx==1.9.4"          # campus navigation (map routing + recorded routes)
pip install "transformers==4.46.3"  # depth / stairs / free space
```
If one fails to install, Jarvis still runs - that feature just stays off. Send the error.

## 5. Make YOLO fast (once, inside the container)

```
cd /jarvis
python3 tools/export_tensorrt.py
```
Takes several minutes per model. It creates `yolov8n.engine` and `best.engine`; Jarvis uses them
automatically. Re-run it if you change `yolo_imgsz`.

## 6. Camera, GPS, sound

- **Camera:** phone and Jetson on the same Wi-Fi/hotspot. Put the IP Webcam address in
  `config.json` -> `camera_url` (e.g. `http://192.168.43.1:8080/video`).
- **GPS over USB:** on the Jetson host (outside the container): `sudo apt install -y adb`, plug
  the phone in, then keep this running in a second terminal:
  `while true; do adb reverse tcp:8081 tcp:8081; sleep 5; done`
  Traccar URL stays `http://127.0.0.1:8081`.
  **GPS over Wi-Fi instead:** Traccar URL `http://<jetson-wifi-ip>:8081`.
- **Microphone = the phone (no USB mic needed):** in IP Webcam turn on audio
  (Settings -> Audio mode -> Enabled), then start Jarvis with `--mic phone`. Jarvis listens to
  the phone's mic over Wi-Fi (`http://PHONE-IP:8080/audio.wav`). Test that URL in a browser first.
- **Sound:** plug a USB headset into the Jetson. Check inside the container with `arecord -l` and
  `aplay -l`. Pick the mic with `--mic <number or name>`.

## 7. Start Jarvis (inside the container)

```
cd /jarvis
python3 assistant.py --no-show
```
`--no-show` because the container has no window access. On the Jetson Jarvis starts in **vision mode** (obstacle alerts + Gemini; navigation still works when you say "take me to ..."). Add `--nav-only` for navigation-only mode.

## Power

"System throttled due to Overcurrent" means too little power. Use a **5V 4A barrel-jack
adapter with the jumper on J48**, and `sudo nvpmodel -m 0 && sudo jetson_clocks` on the host.
