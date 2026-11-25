import cv2
import pyttsx3
import os
import threading
import time
from datetime import datetime
import argparse
import hashlib
import torch
import sys
import logging
import math
import queue
import urllib.request
import asyncio
import tempfile
import edge_tts
from collections import deque
from itertools import count
from voice_engine import VoiceEngine
from gps_receiver import start_gps_server, get_current_location, get_lan_ips, get_gpslogger_url
from risk_scoring import RiskScoringEngine
from hazard_database import HazardDatabase
from route_optimizer import RouteOptimizer, compute_calibrated_step_length
from turn_by_turn import TurnByTurnNavigator
from floor_tracker import FloorTracker
from ultralytics import YOLO
from gtts import gTTS
import pygame
import uuid
import numpy as np
import re
import json

# Link the 3D Vision modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'Vision'))
from perception.depth import DepthEstimator
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine
from perception.stair_detector import StairDetector
from haptics import HapticFeedback

def parse_args(argv=None):
    """Parse CLI flags for display mode and camera stream override."""
    parser = argparse.ArgumentParser(description="Jarvis Navigation Assistant")
    parser.add_argument("--show", action="store_true", help="Display annotated Jarvis View window")
    parser.add_argument("--camera", type=str, default=None, help="Camera stream URL (overrides config.json camera_url)")
    args, _unknown = parser.parse_known_args(argv)
    return args


def resolve_camera_url(args, config_data):
    """Return CLI --camera override if supplied, otherwise config camera_url."""
    cli_url = getattr(args, "camera", None) if args is not None else None
    if cli_url and str(cli_url).strip():
        return str(cli_url).strip()
    return get_camera_url(config_data)

# Dynamic navigation class mapper
def build_nav_class_names(nav_names):
    """Dynamically map nav_model classes to canonical obstacle labels (ignoring traffic lights)."""
    if not nav_names:
        return {}
    mapped = {}
    for cls_id, raw_name in nav_names.items():
        name_lower = str(raw_name).lower().strip()
        if ("green" in name_lower or "red" in name_lower or "yellow" in name_lower) and ("light" in name_lower or "traffic" in name_lower):
            continue
        elif "door" in name_lower:
            mapped[cls_id] = "door"
        elif "sidewalk" in name_lower or "side_walk" in name_lower:
            mapped[cls_id] = "sidewalk"
        elif "pothole" in name_lower:
            mapped[cls_id] = "pothole"
        elif "stair" in name_lower:
            mapped[cls_id] = "stair"
        else:
            mapped[cls_id] = name_lower.replace("_", " ")
    return mapped

def unpack_yolo_box(box):
    """Unpack YOLO box coordinates, class, track id, and confidence into Python primitives."""
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    coords = (float(x1), float(y1), float(x2), float(y2))
    cls_id = int(box.cls[0].item())
    obj_id = int(box.id[0].item()) if box.id is not None else -1
    conf = float(box.conf[0].item()) if getattr(box, "conf", None) is not None else 1.0
    return coords, cls_id, obj_id, conf

def compute_camera_motion(all_boxes, last_frame_object_centers, frame_width):
    """Compute horizontal median shift across tracked objects using Python floats."""
    x_shifts = []
    all_object_centers = {}
    for coords, _obs_type, obj_id in all_boxes:
        if obj_id != -1:
            x1, _, x2, _ = coords
            cx = float((x1 + x2) / 2.0)
            all_object_centers[obj_id] = cx
            if obj_id in last_frame_object_centers:
                x_shifts.append(float(cx - last_frame_object_centers[obj_id]))

    median_shift = float(np.median(x_shifts)) if x_shifts else 0.0
    significant_camera_motion = abs(median_shift) > (frame_width * 0.05)
    return significant_camera_motion, all_object_centers

def update_object_history(object_history, obj_id, obs_type, box_area, center_x, frame_count, frame_width, significant_camera_motion):
    """Update tracked object area/center history as Python floats and detect receding/passing."""
    moving_away = False
    passing_safely = False

    if obj_id != -1 and obs_type in ['car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck']:
        if obj_id not in object_history:
            object_history[obj_id] = {"areas": deque(maxlen=8), "xs": deque(maxlen=8), "last_seen": frame_count}

        hist = object_history[obj_id]
        hist["last_seen"] = frame_count
        hist["areas"].append(float(box_area))
        hist["xs"].append(float(center_x))

        # Need at least 5 frames of history for logic
        if not significant_camera_motion and len(hist["areas"]) >= 5:
            # 1. moving_away: last 4 areas each < 0.97 * previous
            areas = list(hist["areas"])[-5:]
            shrinking = True
            for i in range(1, 5):
                if areas[i] >= areas[i-1] * 0.97:
                    shrinking = False
                    break
            moving_away = shrinking

            # 2. passing_safely
            xs = list(hist["xs"])[-5:]
            # Monotonic shift in one direction
            dxs = [xs[i] - xs[i-1] for i in range(1, 5)]
            is_monotonic = all(d > 0 for d in dxs) or all(d < 0 for d in dxs)

            if is_monotonic:
                total_shift = abs(xs[-1] - xs[-5])
                is_wide_shift = total_shift > (frame_width * 0.10)

                # Outside central band and moving further out
                is_outside = (xs[-1] < frame_width * 0.35) or (xs[-1] > frame_width * 0.65)
                moving_out = (xs[-1] - xs[-2]) * (xs[-1] - (frame_width / 2.0)) > 0

                # Not growing (last area not > 1.05 * first area)
                not_growing = areas[-1] <= areas[-5] * 1.05

                passing_safely = is_wide_shift and is_outside and moving_out and not_growing

    return moving_away, passing_safely

# Ensure the script runs in its own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load configuration via shared config manager
from config_manager import (
    load_config,
    save_config,
    get_active_mode,
    get_active_profile,
    set_active_mode,
    get_step_length,
    set_step_length,
    get_camera_url,
)

APP_CONFIG = load_config()
DEBUG_DEPTH = APP_CONFIG.get("debug_depth", False) or os.environ.get("DEBUG_DEPTH", "false").lower() in ("1", "true")
DEBUG_STAIRS = APP_CONFIG.get("debug_stairs", False) or os.environ.get("DEBUG_STAIRS", "false").lower() in ("1", "true")

# Disable ultralytics logging
logging.getLogger("ultralytics").setLevel(logging.ERROR)

# Initialize pygame mixer for audio
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
pygame.mixer.init()

# Queue & disk cache for TTS (priority: 0=hazard, 1=system/QA, 2=navigation)
PRIORITY_HAZARD = 0
PRIORITY_SYSTEM = 1
PRIORITY_NAV = 2
TTS_CACHE_DIR = "tts_cache"
EDGE_TTS_VOICE = "en-US-JennyNeural"
tts_queue = queue.PriorityQueue()
_tts_seq = count()
current_tts_priority = 99
last_hazard_spoken_time = 0.0

def get_tts_cache_path(phrase, cache_dir=TTS_CACHE_DIR):
    """Return a deterministic MP3 path for a normalized phrase in cache_dir."""
    norm = " ".join(str(phrase).strip().split())
    digest = hashlib.sha1(norm.lower().encode("utf-8")).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "_", norm.lower()).strip("_")[:32] or "phrase"
    return os.path.join(cache_dir, f"{slug}_{digest}.mp3")

def build_alert_vocabulary(config_data, class_names=None):
    """Build the fixed alert and status vocabulary for pre-cached Edge-TTS playback."""
    phrases = set()
    commands = ["Stop.", "Move left.", "Move right."]
    locations = ["ahead", "left", "right"]

    obstacle_names = {
        "Wall",
        "Large structure",
        "obstacle",
        "stairs down",
        "stairs up",
    }
    modes = (config_data or {}).get("modes", {})
    for mode_prof in modes.values():
        for cls_name in mode_prof.get("valid_nav_classes", []):
            if cls_name not in ("traffic light", "stop sign"):
                obstacle_names.add(cls_name)
    if class_names:
        for obs_name in class_names.values():
            if obs_name not in ("sidewalk", "green light", "red light", "yellow light"):
                obstacle_names.add(obs_name)

    for cmd in commands:
        phrases.add(cmd)

    for obs in obstacle_names:
        for loc in locations:
            phrases.add(f"{obs.capitalize()} {loc}.")

    phrases.add("Very close.")
    for step in range(0, 11):
        step_word = "step" if step == 1 else "steps"
        phrases.add(f"{step} {step_word}.")

    fixed_phrases = [
        "Path is clear.",
        "Caution.",
        "Surface change ahead.",
        "Sidewalk curves left ahead.",
        "Sidewalk curves right ahead.",
        "Drifting right.",
        "Step left.",
        "Drifting left.",
        "Step right.",
        "Indoor mode.",
        "Outdoor mode.",
        "Mode switch error.",
        "Location not available.",
        "Yes, sir?",
        "Shutting down.",
        "Goodbye, sir.",
        "Camera not available.",
        "Retrying.",
        "Initializing protocols, sir.",
        "Please wait while I load the 3D vision systems.",
        "This may take a moment.",
        "Systems online.",
        "I am scanning the area.",
        "Say 'computer' if you need my assistance.",
    ]
    phrases.update(fixed_phrases)
    return sorted(phrases)

def pregenerate_tts_cache(phrases, cache_dir=TTS_CACHE_DIR, voice=EDGE_TTS_VOICE, max_concurrency=6):
    """Pre-generate missing vocabulary phrases into cache_dir using Edge-TTS."""
    os.makedirs(cache_dir, exist_ok=True)
    missing = []
    for phrase in phrases:
        path = get_tts_cache_path(phrase, cache_dir=cache_dir)
        if not (os.path.exists(path) and os.path.getsize(path) > 0):
            missing.append((phrase, path))

    cached_count = len(phrases) - len(missing)
    if not missing:
        print(f"[TTS Cache] All {cached_count} alert phrases already cached in '{cache_dir}'.")
        return cached_count, 0

    print(f"[TTS Cache] {cached_count}/{len(phrases)} cached; pre-generating {len(missing)} alert phrases...")

    async def _generate_all():
        sem = asyncio.Semaphore(max_concurrency)
        generated = 0

        async def _gen_one(phrase, out_path):
            nonlocal generated
            async with sem:
                tmp_path = f"{out_path}.tmp"
                try:
                    communicate = edge_tts.Communicate(phrase, voice)
                    await communicate.save(tmp_path)
                    if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                        os.replace(tmp_path, out_path)
                        generated += 1
                    elif os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except Exception as exc:
                    print(f"[TTS Cache] Failed '{phrase}': {exc}")
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except OSError:
                        pass

        await asyncio.gather(*(_gen_one(p, out) for p, out in missing))
        return generated

    try:
        generated_count = asyncio.run(_generate_all())
    except Exception as exc:
        print(f"[TTS Cache] Async cache warmup error: {exc}")
        generated_count = 0

    print(f"[TTS Cache] Ready ({cached_count + generated_count}/{len(phrases)} phrases available).")
    return cached_count, generated_count

def _enqueue_tts(text, allow_network=True, priority=PRIORITY_SYSTEM, enqueued_at=None):
    """Push a speech sentence onto the priority queue with FIFO sequence tie-breaking."""
    if enqueued_at is None:
        enqueued_at = time.perf_counter()
    tts_queue.put((int(priority), next(_tts_seq), text.strip(), enqueued_at, bool(allow_network)))

def speak(text, allow_network=True, priority=PRIORITY_SYSTEM):
    print(f"\nJarvis: {text}")
    
    # Split the text into individual sentences so the voice engine can start 
    # speaking the first sentence instantly without waiting to buffer the whole paragraph!
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    now = time.perf_counter()
    for sentence in sentences:
        if sentence.strip():
            _enqueue_tts(sentence, allow_network=allow_network, priority=priority, enqueued_at=now)

def clear_tts_queue():
    # Clear all pending messages in the queue
    while not tts_queue.empty():
        try:
            tts_queue.get_nowait()
        except queue.Empty:
            break
    # Stop whatever is currently playing right now
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# Global state
quit_flag = False
is_speaking = False
question_queue = queue.Queue()

class CameraFeed:
    def __init__(self, url, width=640, height=480):
        self.cap = cv2.VideoCapture(url)
        self.target_width = width
        self.target_height = height
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret = False
        self.frame = None
        self.frame_seq = 0
        self.last_read_seq = -1
        self.running = bool(self.cap.isOpened())
        self.cond = threading.Condition()
        self.thread = None
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                self.ret = ret
                self.frame = frame
                self.frame_seq = 1
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
        
    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not self.running:
                break
            if ret and frame is not None:
                if frame.shape[1] != self.target_width or frame.shape[0] != self.target_height:
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                with self.cond:
                    self.ret = ret
                    self.frame = frame
                    self.frame_seq += 1
                    self.cond.notify_all()
            else:
                with self.cond:
                    self.ret = False
                time.sleep(0.005)
                
    def read(self, timeout=0.5):
        with self.cond:
            if self.frame_seq <= self.last_read_seq and self.running:
                self.cond.wait(timeout=timeout)
            self.last_read_seq = self.frame_seq
            return self.ret, self.frame
            
    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        self.cap.release()
        
    def isOpened(self):
        return self.cap.isOpened()


def connect_camera_with_retry(
    camera_url,
    width=640,
    height=480,
    max_wait_s=60.0,
    retry_interval_s=5.0,
    camera_factory=CameraFeed,
    speak_fn=speak,
    monotonic_fn=time.monotonic,
    sleep_fn=time.sleep,
):
    """Try opening camera_url; on failure speak notice and retry every 5 s up to 60 s."""
    start = monotonic_fn()
    print(f"[Camera] Trying stream URL: {camera_url}")
    cap = camera_factory(camera_url, width=width, height=height)
    if cap.isOpened():
        return cap

    if hasattr(cap, "release"):
        cap.release()
    speak_fn("Camera not available. Retrying.")

    while True:
        elapsed = monotonic_fn() - start
        remaining = max_wait_s - elapsed
        if remaining <= 0:
            break
        sleep_fn(min(retry_interval_s, remaining))
        elapsed = monotonic_fn() - start
        print(f"[Camera] Retrying stream URL ({elapsed:.0f}s/{max_wait_s:.0f}s): {camera_url}")
        cap = camera_factory(camera_url, width=width, height=height)
        if cap.isOpened():
            return cap
        if hasattr(cap, "release"):
            cap.release()

    return None

def tts_loop():
    global quit_flag, is_speaking, current_tts_priority

    # Initialize offline fallback engine (for when internet drops)
    try:
        import pyttsx3
        offline_engine = pyttsx3.init()
        voices = offline_engine.getProperty('voices')
        if len(voices) > 1:
            offline_engine.setProperty('voice', voices[1].id)
        offline_engine.setProperty('rate', 175)
    except:
        offline_engine = None

    while not quit_flag:
        try:
            item = tts_queue.get(timeout=0.2)
            if isinstance(item, tuple) and len(item) == 5:
                item_priority, _seq, text_to_speak, enqueued_at, allow_network = item
            elif isinstance(item, tuple) and len(item) == 3:
                text_to_speak, enqueued_at, allow_network = item
                item_priority = PRIORITY_SYSTEM
            elif isinstance(item, tuple):
                text_to_speak, enqueued_at = item
                allow_network = True
                item_priority = PRIORITY_SYSTEM
            else:
                text_to_speak, enqueued_at, allow_network, item_priority = item, None, True, PRIORITY_SYSTEM
            current_tts_priority = item_priority
            is_speaking = True

            cache_path = get_tts_cache_path(text_to_speak)
            if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
                try:
                    pygame.mixer.music.load(cache_path)
                    pygame.mixer.music.play()
                    if enqueued_at is not None:
                        tts_ms = (time.perf_counter() - enqueued_at) * 1000.0
                        print(f"[TTS Latency] {tts_ms:.1f} ms [CACHE] -> \"{text_to_speak}\"")
                    while pygame.mixer.music.get_busy() and not quit_flag:
                        pygame.time.Clock().tick(60)
                    pygame.mixer.music.unload()
                except Exception as e:
                    print(f"[TTS Cache Playback Error]: {e}")
                current_tts_priority = 99
                is_speaking = False
                continue

            if not allow_network:
                if offline_engine:
                    offline_engine.say(text_to_speak)
                    offline_engine.runAndWait()
                else:
                    print(f"[TTS Cache Miss - Offline]: {text_to_speak}")
                current_tts_priority = 99
                is_speaking = False
                continue
            
            async def generate_and_play():
                communicate = edge_tts.Communicate(text_to_speak, EDGE_TTS_VOICE)
                
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
                temp_file.close()
                
                try:
                    await communicate.save(temp_file.name)
                    
                    pygame.mixer.music.load(temp_file.name)
                    pygame.mixer.music.play()
                    if enqueued_at is not None:
                        tts_ms = (time.perf_counter() - enqueued_at) * 1000.0
                        print(f"[TTS Latency] {tts_ms:.1f} ms [LIVE] -> \"{text_to_speak}\"")
                    
                    while pygame.mixer.music.get_busy() and not quit_flag:
                        pygame.time.Clock().tick(60)
                        
                    pygame.mixer.music.unload()
                except Exception as e:
                    print(f"[Edge TTS Error]: {e}")
                    print("[System]: Network dropped. Falling back to offline voice engine.")
                    if offline_engine:
                        offline_engine.say(text_to_speak)
                        offline_engine.runAndWait()
                finally:
                    try:
                        os.remove(temp_file.name)
                    except:
                        pass

            asyncio.run(generate_and_play())
            current_tts_priority = 99
            is_speaking = False
        except queue.Empty:
            pass
        except Exception as e:
            print(f"[TTS Error]: {e}")
            current_tts_priority = 99
            is_speaking = False

def listen_loop():
    global quit_flag, question_queue
    
    # Initialize the new Voice Engine
    voice_engine = VoiceEngine(wake_word="computer")

    # Also start a keyboard thread as backup
    def keyboard_listener():
        global quit_flag, question_queue
        while not quit_flag:
            user_input = sys.stdin.readline().strip()
            if user_input.lower() == 'quit':
                quit_flag = True
            elif user_input == '':
                question_queue.put("Look at the image. Give me a 2-word navigation command.")
            else:
                question_queue.put(user_input)
                
    threading.Thread(target=keyboard_listener, daemon=True).start()

    # Callback when wake word is heard
    def on_wake_word(text=""):
        command = text.lower()
        # Remove the wake word from the question
        for alias in ["computer"]:
            command = command.replace(alias, "")
        command = command.strip()

        if len(command) > 3:
            print(f"You asked: {command}")
            clear_tts_queue() # Interrupt!
            question_queue.put(command)
            return

        clear_tts_queue() # Interrupt!
        speak("Yes, sir?")
        print("\nListening for your command...")

        # Listen for the actual command
        cmd_text = voice_engine.listen_for_command(timeout=5)
        print(f"You asked: {cmd_text}")

        if cmd_text:
            question_queue.put(cmd_text)
            
    # Start continuous background listening
    voice_engine.start_listening_for_wakeword(on_wake_word)
    
    # Keep the thread alive until quit_flag
    while not quit_flag:
        time.sleep(1)

def ask_gemini(question, image_path):
    system_prompt = (
        "You are Jarvis, a helpful AI assistant. You can see images from the user's camera. "
        "The user will ask you questions about what is in front of them. "
        "Give a conversational, descriptive answer in one or two short sentences."
    )
    
    try:
        from google import genai
        from google.genai import types
        import PIL.Image
        
        # Initialize the new SDK client
        client = genai.Client(api_key="REMOVED_KEY")
        
        # Open the image and ensure it gets closed when done to prevent file locking
        with PIL.Image.open(image_path) as img:
            response = client.models.generate_content_stream(
                model='gemini-2.5-flash',
                contents=[question, img],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
                )
            )
            
            buffer = ""
            for chunk in response:
                content = chunk.text
                if not content:
                    continue
                print(content, end='', flush=True)
                buffer += content
                
                # If we hit punctuation, flush buffer to TTS
                if any(punc in buffer for punc in ['.', '!', '?']):
                    sentences = re.split(r'(?<=[.!?]) +', buffer.strip())
                    if len(sentences) > 1:
                        # Keep the last incomplete sentence in buffer
                        buffer = sentences[-1]
                        for sentence in sentences[:-1]:
                            if sentence.strip():
                                _enqueue_tts(sentence.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                    elif buffer.endswith('.') or buffer.endswith('!') or buffer.endswith('?'):
                        _enqueue_tts(buffer.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                        buffer = ""
            
            # Flush any remaining text
            if buffer.strip():
                _enqueue_tts(buffer.strip(), allow_network=True, priority=PRIORITY_SYSTEM)
                
            print() # New line after generation
            
    except Exception as e:
        print(f"\nError communicating with Gemini: {e}")
        speak("I apologize, sir. I seem to be having trouble connecting to Google's servers.")

def main():
    global quit_flag, question_queue, APP_CONFIG, DEBUG_DEPTH, DEBUG_STAIRS, last_hazard_spoken_time

    args = parse_args()
    show_window = args.show
    use_cuda_half = torch.cuda.is_available()
    
    speak("Initializing protocols, sir. Please wait while I load the 3D vision systems. This may take a moment.", allow_network=False)
    
    print("Loading 3D Depth Engine...")
    active_mode = get_active_mode(APP_CONFIG)
    active_profile = get_active_profile(APP_CONFIG, active_mode)
    try:
        dist_engine = DistanceEngine(APP_CONFIG, mode=active_mode)
        free_space_engine = FreeSpaceEngine(dist_engine, APP_CONFIG, mode=active_mode)
        depth_estimator = DepthEstimator(APP_CONFIG, active_mode=active_mode)
        stair_detector = StairDetector(APP_CONFIG, mode=active_mode)
    except Exception as e:
        print(f"Warning: Could not load 3D Depth Engine. {e}")
        dist_engine = DistanceEngine(APP_CONFIG, mode=active_mode)
        depth_estimator = None
        free_space_engine = None
        stair_detector = None
        
    print("Loading Standard YOLO model...")
    yolo_model = YOLO('yolov8n.pt')
    print("Loading Custom Navigation model...")
    try:
        nav_model = YOLO('runs/detect/train-6/weights/best.pt')
        class_names = build_nav_class_names(nav_model.names)
    except Exception as e:
        print(f"Warning: Could not load custom navigation model. {e}")
        nav_model = None
        class_names = {}

    # Pre-generate fixed alert vocabulary audio cache before starting live scan
    pregenerate_tts_cache(build_alert_vocabulary(APP_CONFIG, class_names))

    # Start TTS loop thread early so camera retry & startup notices are spoken
    tts_thread = threading.Thread(target=tts_loop, daemon=True)
    tts_thread.start()
    
    # --- INITIALIZE ADVANCED NAVIGATION MODULES ---
    print("Starting GPS Server...")
    start_gps_server(port=8081)
    
    risk_engine = RiskScoringEngine()
    hazard_db = HazardDatabase()
    route_optimizer = RouteOptimizer(hazard_db)
    navigator = TurnByTurnNavigator(route_optimizer, step_length=get_step_length(APP_CONFIG))
    haptics = HapticFeedback()
    floor_tracker = FloorTracker()
    
    camera_url = resolve_camera_url(args, APP_CONFIG)
    cap = connect_camera_with_retry(camera_url, width=640, height=480)
    if cap is None:
        speak("Error, sir. I am unable to access the phone camera feed at that IP address.")
        return

    # Start audio listener thread
    t = threading.Thread(target=listen_loop, daemon=True)
    t.start()
    
    cam_height = float(active_profile.get("camera_height_meters", 1.25))
    lan_ips = get_lan_ips()
    speak(f"Systems online. {active_mode.capitalize()} mode. I am scanning the area. Say 'computer' if you need my assistance.", allow_network=False)
    print("\n" + "="*60)
    print("SAY 'COMPUTER' to ask a question, or press ENTER as a backup.")
    print(f"CAMERA HEIGHT: {cam_height:.2f} m ({active_mode} profile)")
    print(f"DISPLAY WINDOW (--show): {'ON' if show_window else 'OFF (headless low-latency)'}")
    print("GPSLOGGER PHONE URL:")
    for ip in lan_ips:
        print(f"  {get_gpslogger_url(ip, 8081)}")
    print("Type 'quit' and press ENTER to exit.")
    print("="*60 + "\n")

    # If no fix has arrived 30 s after startup, speak "Location not available." once
    def check_initial_gps():
        time.sleep(30.0)
        if not quit_flag and get_current_location() is None:
            speak("Location not available.", allow_network=False)

    threading.Thread(target=check_initial_gps, daemon=True).start()
    
        # Alert Cooldown Constants
    HAZARD_COOLDOWN = 1.5  # Cooldown for new/different obstacles
    REPEAT_COOLDOWN = 8.0  # Cooldown for the exact same obstacle, same distance
    URGENT_STEPS = 2       # Distance threshold for urgent hazards

    last_hazard_time = 0   # Time when the last hazard was announced
    last_clear_time = 0    # Time when "Path is clear." was last announced

    # State tracking to avoid spamming the exact same warning
    last_spoken_obstacle = ""
    last_spoken_distance = 0
    last_spoken_is_urgent = False # Track if the last spoken hazard was urgent

    # Advanced Navigation Feature States
    object_history = {} # Tracks temporal box sizes for collision prediction
    highest_y_history = deque(maxlen=5) # Tracker for floor drop-off
    frame_count = 0 # Frame counter for object_history cleanup
    all_object_centers = {} # Tracks current frame centers for camera motion guard
    last_frame_object_centers = {} # Centers from previous frame for motion guard
    last_drift_warning = 0 # Cooldown for sidewalk drift
    zero_step_obstacle_type = None # Type of obstacle currently at 0 steps
    zero_step_start_time = None # Continuous 0-step timer for silent mode
    prev_raw_depth = None
    prev_safe_floor_mask = None
    prev_stair_result = None
    prev_path_blocked = False
    calibration_start_fix = None
    last_waiting_gps_warning = 0.0

    # Per-stage latency profiling accumulators (printed every 50 frames)
    perf_keys = ("capture", "yolo_std", "yolo_nav", "depth", "stair", "floor", "display", "total")
    perf_totals = {k: 0.0 for k in perf_keys}
    perf_count = 0
    
    while not quit_flag:
        t_loop_start = time.perf_counter()
        t_stage = time.perf_counter()
        ret, frame = cap.read()
        t_capture = time.perf_counter() - t_stage
        if not ret:
            continue

        # Turn-by-turn campus navigation tick (hazards always take priority)
        if navigator.active:
            cur_loc = get_current_location()
            hazard_active = (is_speaking and current_tts_priority == PRIORITY_HAZARD) or (
                (time.time() - last_hazard_spoken_time) < 1.5
            )
            valid_fix, _fix_err = route_optimizer.validate_gps_fix(cur_loc)
            if not valid_fix:
                if time.time() - last_waiting_gps_warning > 10.0:
                    speak("Waiting for location.", allow_network=False, priority=PRIORITY_NAV)
                    last_waiting_gps_warning = time.time()
            nav_events = navigator.update(cur_loc, hazard_active=hazard_active)
            for _ev_type, nav_msg, nav_allow_net in nav_events:
                speak(nav_msg, allow_network=nav_allow_net, priority=PRIORITY_NAV)
            
        # Check if the user asked a question
        if not question_queue.empty():
            question = question_queue.get()
            question_lower = question.lower().strip()
            
            # --- INDOOR / OUTDOOR MODE COMMANDS (Parsed locally before Gemini) ---
            # Tolerate Whisper mis-transcriptions like "in door", "out door"
            normalized_mode_cmd = re.sub(r"\bin\s+door\b", "indoor", question_lower)
            normalized_mode_cmd = re.sub(r"\bout\s+door\b", "outdoor", normalized_mode_cmd)

            if re.search(r"\bwhich\s+mode\b", normalized_mode_cmd):
                speak(f"{active_mode.capitalize()} mode.")
                continue

            target_mode = None
            if re.search(r"\b(switch\s+to\s+indoor|indoor\s+mode)\b", normalized_mode_cmd):
                target_mode = "indoor"
            elif re.search(r"\b(switch\s+to\s+outdoor|outdoor\s+mode)\b", normalized_mode_cmd):
                target_mode = "outdoor"

            if target_mode:
                active_mode = target_mode
                set_active_mode(active_mode)
                APP_CONFIG = load_config()
                DEBUG_DEPTH = APP_CONFIG.get("debug_depth", False) or os.environ.get("DEBUG_DEPTH", "false").lower() in ("1", "true")
                DEBUG_STAIRS = APP_CONFIG.get("debug_stairs", False) or os.environ.get("DEBUG_STAIRS", "false").lower() in ("1", "true")
                active_profile = get_active_profile(APP_CONFIG, active_mode)
                if depth_estimator:
                    depth_estimator.set_mode(active_mode)
                dist_engine.update_profile(active_profile)
                if stair_detector:
                    stair_detector.update_mode(active_mode, APP_CONFIG)
                    stair_detector.reset()
                switch_ok = True
                if free_space_engine:
                    free_space_engine.update_profile(active_profile)
                    expected_scale = float(active_profile.get("depth_scale", 1.0))
                    if (free_space_engine.dist_engine is not dist_engine or
                            free_space_engine.dist_engine.depth_scale != expected_scale or
                            dist_engine.depth_scale != expected_scale):
                        print(f"[ModeSwitch ERROR] Engine or depth_scale mismatch: "
                              f"shared={free_space_engine.dist_engine is dist_engine}, "
                              f"fse_scale={getattr(free_space_engine.dist_engine, 'depth_scale', None)}, "
                              f"dist_scale={getattr(dist_engine, 'depth_scale', None)}, "
                              f"expected={expected_scale}")
                        speak("Mode switch error.", allow_network=False)
                        switch_ok = False

                # Clear tracking histories and cached depth/floor state
                object_history.clear()
                highest_y_history.clear()
                prev_raw_depth = None
                prev_safe_floor_mask = None
                prev_stair_result = None
                prev_path_blocked = False

                if switch_ok:
                    speak(f"{active_mode.capitalize()} mode.", allow_network=False)
                continue

            # --- STRIDE CALIBRATION COMMANDS ---
            if re.search(r"\bcalibrate\s+steps?\b", question_lower):
                loc = get_current_location()
                valid_fix, fix_err = route_optimizer.validate_gps_fix(loc)
                if not valid_fix:
                    speak(fix_err)
                else:
                    calibration_start_fix = (loc.lat, loc.lon)
                    speak("Walk twenty steps and say done.")
                continue

            if calibration_start_fix is not None and re.search(r"\bdone\b", question_lower):
                loc = get_current_location()
                valid_fix, fix_err = route_optimizer.validate_gps_fix(loc)
                if not valid_fix:
                    speak(fix_err)
                    continue
                step_len = compute_calibrated_step_length(
                    calibration_start_fix[0], calibration_start_fix[1],
                    loc.lat, loc.lon, num_steps=20,
                )
                calibration_start_fix = None
                if step_len is None:
                    speak("Calibration failed, try again on a straight road.")
                else:
                    APP_CONFIG = set_step_length(step_len)
                    dist_engine.set_step_length(step_len)
                    navigator.step_length = step_len
                    speak(f"Step length calibrated to {step_len:.2f} meters.")
                continue

            # --- LOCAL CAMPUS TURN-BY-TURN COMMANDS (Parsed before Gemini) ---
            handled_nav, nav_msgs = navigator.handle_command(question, loc=get_current_location())
            if handled_nav:
                for nav_msg in nav_msgs:
                    speak(nav_msg, allow_network=True, priority=PRIORITY_NAV)
                last_warning_time = time.time()
                continue
            
            # Save current frame
            image_path = "temp_capture.jpg"
            cv2.imwrite(image_path, frame)
            
            speak("Processing visual data, sir.")
            print("Jarvis is thinking... (Gemini 2.5 Flash)")
            print("Jarvis: ", end='', flush=True)
            ask_gemini(question, image_path)
            
            # Cleanup
            if os.path.exists(image_path):
                os.remove(image_path)
            
            print("\nResuming navigation scan...")
            last_warning_time = time.time() 
            continue
            
        # --- Navigation Mode ---
        run_depth_frame = (frame_count % 2 == 0)

        t_stage = time.perf_counter()
        results_standard = yolo_model.track(frame, persist=True, imgsz=416, half=use_cuda_half, verbose=False)
        t_yolo_std = time.perf_counter() - t_stage

        t_stage = time.perf_counter()
        results_nav = nav_model(frame, imgsz=416, half=use_cuda_half, verbose=False) if nav_model else None
        t_yolo_nav = time.perf_counter() - t_stage
        
        height, width, _ = frame.shape
        screen_area = height * width
        
        obstacle_detected = False
        obstacle_location = "ahead"
        distance_steps = 0
        obstacle_type = "obstacle"
        nav_command = "Stop"
        
        # Combine boxes from both models
        all_boxes = []
        # Filter objects based on active profile valid navigation classes
        current_valid_classes = active_profile.get('valid_nav_classes', [
            'car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck', 
            'fire hydrant', 'bench', 'dog', 'cat'
        ])
        
        for result in results_standard:
            for box in result.boxes:
                coords, cls_id, obj_id, _conf = unpack_yolo_box(box)
                cls_name = yolo_model.names[cls_id]
                if cls_name not in current_valid_classes:
                    continue # Skip objects not in active profile
                all_boxes.append((coords, cls_name, obj_id))
                
        if results_nav:
            for result in results_nav:
                for box in result.boxes:
                    coords, cls_id, _obj_id, _conf = unpack_yolo_box(box)
                    if cls_id not in class_names:
                        continue # Ignore ignored classes (e.g., traffic lights)
                    obs_name = class_names[cls_id]
                    all_boxes.append((coords, obs_name, -1))
                    
        # --- Pre-calculate Depth for filtering (every 2nd frame; reuse previous in between) ---
        t_stage = time.perf_counter()
        if run_depth_frame and depth_estimator:
            raw_depth = depth_estimator.estimate(frame)
            prev_raw_depth = raw_depth
            t_depth = time.perf_counter() - t_stage
        else:
            raw_depth = prev_raw_depth
            t_depth = 0.0
        
        # --- PERCEPTUAL RISK SCORING ---
        # --- CAMERA MOTION GUARD ---
        # Compute median x-shift of all tracked boxes vs last frame
        significant_camera_motion, all_object_centers = compute_camera_motion(
            all_boxes, last_frame_object_centers, width
        )
        last_frame_object_centers = all_object_centers

        highest_risk_score = 0
        largest_box_area = 0.0
        largest_detection = None

        # UI display cap (applied before announcing to user)
        def display_score(score):
            return min(100.0, score)

        for coords, obs_type, obj_id in all_boxes:
            x1, y1, x2, y2 = coords
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)

            center_x = float((x1 + x2) / 2.0)
            box_area = float((x2 - x1) * (y2 - y1))
            ratio = float(box_area / screen_area)

            # --- SIDEWALK DRIFT & TURN DETECTION ---
            if obs_type == 'sidewalk':
                current_time = time.time()
                box_w = float(x2 - x1)
                box_h = float(y2 - y1)
                is_turn = False
                if box_w > box_h * 1.5:
                    if current_time - last_drift_warning > 7.0:
                        if center_x < width * 0.4:
                            speak("Sidewalk curves left ahead.", allow_network=False)
                            last_drift_warning = current_time
                            is_turn = True
                        elif center_x > width * 0.6:
                            speak("Sidewalk curves right ahead.", allow_network=False)
                            last_drift_warning = current_time
                            is_turn = True
                if not is_turn and current_time - last_drift_warning > 7.0:
                    if center_x < width * 0.35:
                        speak("Drifting right. Step left.", allow_network=False)
                        last_drift_warning = current_time
                    elif center_x > width * 0.65:
                        speak("Drifting left. Step right.", allow_network=False)
                        last_drift_warning = current_time
                continue

            # --- REGION OF INTEREST (ROI) FILTER ---
            if center_x < width * 0.25 or center_x > width * 0.75:
                continue

            # --- PRE-CALCULATE STEPS FOR URGENCY BYPASS ---
            steps = 999
            dist_src = "bbox"
            if raw_depth is not None and ratio > 0:
                box_w = x2_i - x1_i
                box_h = y2_i - y1_i
                if obs_type == "pothole":
                    # For pothole: sample bottom 15% of the box (ground contact point)
                    sample_y1 = max(y1_i, int(y2_i - box_h * 0.15))
                    sample_y2 = y2_i
                    sample_x1 = x1_i
                    sample_x2 = x2_i
                else:
                    # Central 50% of the box (x from 25%–75%, y from 25%–75% of the box)
                    sample_y1 = y1_i + int(box_h * 0.25)
                    sample_y2 = y1_i + int(box_h * 0.75)
                    sample_x1 = x1_i + int(box_w * 0.25)
                    sample_x2 = x1_i + int(box_w * 0.75)

                # Clamp within frame boundaries
                sample_y1 = max(0, min(sample_y1, raw_depth.shape[0]))
                sample_y2 = max(0, min(sample_y2, raw_depth.shape[0]))
                sample_x1 = max(0, min(sample_x1, raw_depth.shape[1]))
                sample_x2 = max(0, min(sample_x2, raw_depth.shape[1]))

                if sample_y2 > sample_y1 and sample_x2 > sample_x1:
                    box_depth_region = raw_depth[sample_y1:sample_y2, sample_x1:sample_x2]
                    if box_depth_region.size > 0:
                        # 25th percentile gives near side of object in metric depth (lower = closer, higher = farther)
                        depth_val = float(np.percentile(box_depth_region, 25))
                        dist_meters = dist_engine.raw_depth_to_meters(depth_val)
                        steps = dist_engine.meters_to_steps(dist_meters)
                        dist_src = "depth"
                    else:
                        steps = int(1.5 / math.sqrt(ratio))
                        dist_meters = steps * dist_engine.step_length
                        depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                        dist_src = "bbox"
                else:
                    steps = int(1.5 / math.sqrt(ratio))
                    dist_meters = steps * dist_engine.step_length
                    depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                    dist_src = "bbox"
            elif ratio > 0:
                steps = int(1.5 / math.sqrt(ratio))
                dist_meters = steps * dist_engine.step_length
                depth_val = dist_meters / max(1e-4, dist_engine.depth_scale)
                dist_src = "bbox"
            else:
                dist_meters = 999.0
                depth_val = 999.0
                dist_src = "bbox"

            if box_area > largest_box_area:
                largest_box_area = float(box_area)
                largest_detection = (obs_type, depth_val, dist_meters, steps, dist_src)

            # --- COLLISION VECTOR PREDICTION (Temporal Tracking) ---
            moving_away, passing_safely = update_object_history(
                object_history,
                obj_id,
                obs_type,
                box_area,
                center_x,
                frame_count,
                width,
                significant_camera_motion,
            )

            # NEVER suppress urgent objects (steps <= 2)
            if (moving_away or passing_safely) and steps > URGENT_STEPS:
                continue # Ignore this object, it's safe!

            # If object is > 0.2% of screen, we calculate risk
            if ratio > 0.002:
                warning_distance = active_profile.get("warning_distance_steps", 5)
                if steps <= warning_distance:
                    if center_x < width * 0.33:
                        temp_location, temp_command = "left", "Move right"
                    elif center_x > width * 0.66:
                        temp_location, temp_command = "right", "Move left"
                    else:
                        temp_location, temp_command = "ahead", "Stop"

                    risk_score = risk_engine.calculate_risk(obs_type, steps, temp_location)
                    if risk_score > highest_risk_score or (risk_score == highest_risk_score and steps < distance_steps):
                        highest_risk_score, obstacle_detected, distance_steps = risk_score, True, steps
                        obstacle_type, obstacle_location, nav_command = obs_type, temp_location, temp_command
                        
        # Calibration aid: print reported dist_meters and steps for the largest detection each frame
        if DEBUG_DEPTH:
            if largest_detection:
                l_type, l_raw, l_scaled, l_steps, l_src = largest_detection
                print(f"[DEBUG_DEPTH] Largest: '{l_type}' | raw={l_raw:.2f}m scaled={l_scaled:.2f}m steps={l_steps} src={l_src}")
            else:
                print("[DEBUG_DEPTH] Largest: None")

        # --- 3D Depth Engine (Generic Obstacles & Walls) ---
        if not obstacle_detected and raw_depth is not None and free_space_engine:
            corridors = free_space_engine.estimate(raw_depth)
            if corridors:
                wall = corridors.get("wall_geometry", {})
                # Check for Wall First
                if wall.get("detected", False):
                    wall_steps = free_space_engine.dist_engine.calculate_safe_forward_steps(wall.get("distance_meters", 999))
                    # Warn if the wall is 0 to 4 steps away
                    if 0 <= wall_steps <= 4:
                        obstacle_detected = True
                        obstacle_type = "Wall"
                        obstacle_location = "ahead"
                        distance_steps = wall_steps
                        nav_command = "Stop"
                
                # Check generic blockages if no wall
                if not obstacle_detected:
                    for direction in ["CENTER", "LEFT", "RIGHT"]:
                        steps = corridors[direction].get("safe_steps", 999)
                        if steps <= 3: # Generic solid objects closer threshold
                            obstacle_detected = True
                            obstacle_type = "Large structure"
                            distance_steps = steps
                            
                            if direction == "LEFT":
                                obstacle_location = "left"
                                nav_command = "Move right"
                            elif direction == "RIGHT":
                                obstacle_location = "right"
                                nav_command = "Move left"
                            else:
                                obstacle_location = "ahead"
                                nav_command = "Stop"
                            break

        # --- 3D Depth-Based Stair & Step-Edge Detector (same frames as depth) ---
        t_stage = time.perf_counter()
        if run_depth_frame:
            stair_result = stair_detector.detect(raw_depth, dist_engine) if (raw_depth is not None and stair_detector) else None
            prev_stair_result = stair_result
            t_stair = time.perf_counter() - t_stage
        else:
            stair_result = prev_stair_result
            t_stair = 0.0

        if stair_result:
            s_type = stair_result["obs_type"]
            s_steps = stair_result["steps"]
            s_location = "ahead"
            s_command = "Stop"
            s_risk = risk_engine.calculate_risk(s_type, s_steps, s_location)
            # Stair detector has highest priority over generic obstacles and surface changes
            if s_risk > highest_risk_score or not obstacle_detected or obstacle_type in ("Wall", "Large structure", "Path Blocked"):
                highest_risk_score = s_risk
                obstacle_detected = True
                obstacle_type = s_type
                obstacle_location = s_location
                distance_steps = s_steps
                nav_command = s_command
                            
        # --- FLOOR TRACKER (Region Growing; same frames as depth) ---
        t_stage = time.perf_counter()
        if run_depth_frame:
            safe_floor_mask, highest_y = floor_tracker.process_frame(frame)
            prev_safe_floor_mask = safe_floor_mask
            t_floor = time.perf_counter() - t_stage
            if safe_floor_mask is not None:
                highest_y_history.append(highest_y)
                # Trigger "Path Blocked" only if median of last 5 > 0.6*height AND at least 4 of the 5 frames individually exceed it
                if len(highest_y_history) == 5:
                    median_y = np.median(highest_y_history)
                    exceeds_threshold_count = sum(1 for y in highest_y_history if y > height * 0.60)
                    prev_path_blocked = (median_y > height * 0.60 and exceeds_threshold_count >= 4)
                else:
                    prev_path_blocked = False
            else:
                highest_y_history.clear()
                prev_path_blocked = False
        else:
            safe_floor_mask = prev_safe_floor_mask
            t_floor = 0.0

        # Stair detector takes priority over surface change in the same frame
        if prev_path_blocked and not obstacle_detected and not stair_result:
            obstacle_detected = True
            obstacle_type = "Path Blocked"
            obstacle_location = "ahead"
            distance_steps = 0 # No step count
            nav_command = "Stop"

        if obstacle_detected:
            current_time = time.time()

            # Continuous 0-step timer for types in ZERO_STEP_SILENT_TYPES
            # Note: "stairs down" is intentionally excluded so it is ALWAYS spoken!
            ZERO_STEP_SILENT_TYPES = ["Wall", "Large structure", "obstacle", "bench", "door", "stairs up"]
            if distance_steps == 0 and obstacle_type in ZERO_STEP_SILENT_TYPES:
                if zero_step_obstacle_type == obstacle_type:
                    # Same type continuing at 0 steps: keep timer running
                    pass
                else:
                    # First contact at 0 steps for this type: start 5s continuous timer
                    zero_step_obstacle_type = obstacle_type
                    zero_step_start_time = current_time
            else:
                # Reset timer if obstacle disappears, moves farther away (> 0 steps), or changes type
                zero_step_obstacle_type = None
                zero_step_start_time = None

            is_urgent_hazard = (
                (distance_steps <= URGENT_STEPS and obstacle_type != "Path Blocked")
                or (obstacle_type == "stairs down" and distance_steps <= 2)
            )

            # Condition 4: is_new also if obstacle moved from > URGENT_STEPS to <= URGENT_STEPS
            is_new_obstacle = (
                (obstacle_type != last_spoken_obstacle)
                or (abs(distance_steps - last_spoken_distance) > 1)
                or (not last_spoken_is_urgent and is_urgent_hazard)
            )

            should_speak = False

            # Condition 3: Urgent hazards announced immediately if new, or if > 2s passed
            if is_urgent_hazard and (is_new_obstacle or (current_time - last_hazard_time > 2.0)):
                should_speak = True
                clear_tts_queue() # AUDIO PRE-EMPTION
            elif is_new_obstacle and (current_time - last_hazard_time > HAZARD_COOLDOWN):
                should_speak = True
            elif (not is_new_obstacle) and (current_time - last_hazard_time > REPEAT_COOLDOWN):
                should_speak = True

            if should_speak:
                # MILITARY-STYLE CALLOUT: Fast and concise
                if obstacle_type == "Path Blocked":
                    msg = "Caution. Surface change ahead."
                elif distance_steps == 0:
                    msg = f"{nav_command}. {obstacle_type.capitalize()} {obstacle_location}. Very close."
                else:
                    spoken_steps = min(int(distance_steps), 10)
                    step_word = "step" if spoken_steps == 1 else "steps"
                    msg = f"{nav_command}. {obstacle_type.capitalize()} {obstacle_location}. {spoken_steps} {step_word}."

                # SILENT HAPTIC MODE:
                # The 5-second continuous timer applies to every type in ZERO_STEP_SILENT_TYPES.
                # Speak at first contact, go haptic-only only after 5 s at 0 steps for the same type.
                is_silenced = (
                    distance_steps == 0
                    and obstacle_type in ZERO_STEP_SILENT_TYPES
                    and zero_step_start_time is not None
                    and (current_time - zero_step_start_time > 5.0)
                )

                if is_silenced:
                    print(f"[Haptic-Only]: {msg}")
                else:
                    speak(msg, allow_network=False, priority=PRIORITY_HAZARD)
                    last_hazard_spoken_time = time.time()
                    navigator.on_hazard_spoken(msg, loc=get_current_location())
                    # Log hazard only when an alert is actually spoken and severe
                    if highest_risk_score >= 70:
                        hazard_db.log_hazard(obstacle_type, display_score(highest_risk_score))

                # Trigger Haptic Feedback (no changes to this part)
                cmd_lower = nav_command.lower()
                if "left" in cmd_lower:
                    haptics.trigger_left()
                elif "right" in cmd_lower:
                    haptics.trigger_right()
                elif "stop" in cmd_lower:
                    haptics.trigger_both()

                last_hazard_time = current_time
                last_spoken_obstacle = obstacle_type
                last_spoken_distance = distance_steps
                last_spoken_is_urgent = is_urgent_hazard

        else:
            # Reset 0-step timer when path is clear
            zero_step_obstacle_type = None
            zero_step_start_time = None
            # If no obstacle is detected, ground fit is clean, and the green carpet is extending safely forward:
            has_bad_floor = bool(stair_detector and stair_detector.has_bad_floor_fit)
            if safe_floor_mask is not None and not has_bad_floor:
                current_time = time.time()
                # Condition (a): first clear after a hazard
                can_speak_first_clear = (last_spoken_obstacle != "Clear" and (current_time - last_hazard_time >= 3.0))

                # Condition (b): periodic repeat while walking freely
                can_speak_repeat_clear = (last_spoken_obstacle == "Clear" and (current_time - last_clear_time >= 10.0))

                if can_speak_first_clear or can_speak_repeat_clear:
                    speak("Path is clear.", allow_network=False)
                    last_clear_time = current_time
                    last_spoken_obstacle = "Clear"
                    last_spoken_distance = 0
                    last_spoken_is_urgent = False # Clear is never urgent
                
        # Display the frame only when --show is passed
        if show_window:
            t_stage = time.perf_counter()
            annotated_frame = results_standard[0].plot()
            
            # --- Draw Floor Segmentation (Green Carpet) ---
            if safe_floor_mask is not None:
                green_overlay = np.zeros_like(annotated_frame)
                green_overlay[safe_floor_mask > 0] = (0, 255, 0) # Solid green where safe
                # Blend it translucently over the camera feed
                cv2.addWeighted(green_overlay, 0.3, annotated_frame, 1.0, 0, annotated_frame)
            
            # 1. Draw Drift Lines (The "Blue Lines" you wanted)
            cv2.line(annotated_frame, (int(width * 0.35), 0), (int(width * 0.35), height), (255, 0, 0), 2)
            cv2.line(annotated_frame, (int(width * 0.65), 0), (int(width * 0.65), height), (255, 0, 0), 2)
            
            # 2. Draw Collision Vector Status
            for coords, obs_type, obj_id in all_boxes:
                if obj_id != -1 and obj_id in object_history:
                    x1, y1, x2, y2 = map(int, coords)
                    current_area = float((x2 - x1) * (y2 - y1))
                    current_center_x = float((x1 + x2) / 2.0)

                    hist = object_history[obj_id]
                    areas = list(hist["areas"])
                    xs = list(hist["xs"])

                    status = None
                    color = (255, 255, 255)
                    if len(areas) >= 5:
                        prev_area = areas[-2]
                        prev_center_x = xs[-2]

                        if current_area < prev_area * 0.97:
                            status = "SAFE (Moving Away)"
                            color = (0, 255, 0) # Green
                        elif abs(current_center_x - prev_center_x) > (width * 0.03):
                            status = "SAFE (Passing By)"
                            color = (255, 255, 0) # Yellow/Cyan-ish
                        else:
                            status = "WARNING (Approaching)"
                            color = (0, 0, 255) # Red

                    if status:
                        # Draw the status text under the bounding box
                        cv2.putText(annotated_frame, status, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 3. Draw custom detections (Sidewalks, Doors) in Orange
            if results_nav:
                for box in results_nav[0].boxes:
                    coords, cls_id, _obj_id, _conf = unpack_yolo_box(box)
                    if cls_id not in class_names:
                        continue
                    x1, y1, x2, y2 = map(int, coords)
                    obs_name = class_names[cls_id].capitalize()
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 165, 255), 3) # Orange
                    cv2.putText(annotated_frame, obs_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)

            # Draw processed-frame wall-clock timestamp for glass-to-glass latency measurement
            ts_str = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            cv2.rectangle(annotated_frame, (8, 8), (245, 44), (0, 0, 0), -1)
            cv2.putText(annotated_frame, ts_str, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

            cv2.imshow("Jarvis View", annotated_frame)
            cv2.waitKey(1)
            t_display = time.perf_counter() - t_stage
        else:
            t_display = 0.0
        t_total = time.perf_counter() - t_loop_start

        perf_totals["capture"] += t_capture
        perf_totals["yolo_std"] += t_yolo_std
        perf_totals["yolo_nav"] += t_yolo_nav
        perf_totals["depth"] += t_depth
        perf_totals["stair"] += t_stair
        perf_totals["floor"] += t_floor
        perf_totals["display"] += t_display
        perf_totals["total"] += t_total
        perf_count += 1
        if perf_count % 50 == 0:
            avg_ms = {k: (perf_totals[k] / 50.0) * 1000.0 for k in perf_keys}
            fps = 1000.0 / avg_ms["total"] if avg_ms["total"] > 0 else 0.0
            print(
                f"[PERF frame {perf_count}] "
                f"capture={avg_ms['capture']:.1f}ms | "
                f"yolo_std={avg_ms['yolo_std']:.1f}ms | "
                f"yolo_nav={avg_ms['yolo_nav']:.1f}ms | "
                f"depth={avg_ms['depth']:.1f}ms | "
                f"floor={avg_ms['floor']:.1f}ms | "
                f"stair={avg_ms['stair']:.1f}ms | "
                f"display={avg_ms['display']:.1f}ms | "
                f"total={avg_ms['total']:.1f}ms ({fps:.2f} FPS)"
            )
            perf_totals = {k: 0.0 for k in perf_keys}

        # --- Increment frame counter and prune stale object_history entries ---
        frame_count += 1
        stale_ids = [oid for oid, hist in object_history.items() if frame_count - hist.get("last_seen", 0) > 30]
        for oid in stale_ids:
            del object_history[oid]

    cap.release()
    if show_window:
        cv2.destroyAllWindows()
    speak("Shutting down. Goodbye, sir.", allow_network=False)

if __name__ == "__main__":
    main()
