import cv2
import pyttsx3
import os
import threading
import time
import sys
import logging
import math
import queue
import urllib.request
import asyncio
import pyttsx3
from voice_engine import VoiceEngine
from gps_receiver import start_gps_server
from risk_scoring import RiskScoringEngine
from hazard_database import HazardDatabase
from route_optimizer import RouteOptimizer
from ultralytics import YOLO
from gtts import gTTS
import pygame
import uuid
import numpy as np
import re

# Link the 3D Vision modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'Vision'))
from perception.depth import DepthEstimator
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine

# Ensure the script runs in its own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Disable ultralytics logging
logging.getLogger("ultralytics").setLevel(logging.ERROR)

# Initialize pygame mixer for audio
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"
pygame.mixer.init()

# Queue for TTS
tts_queue = queue.Queue()

def speak(text):
    print(f"\nJarvis: {text}")
    
    # Split the text into individual sentences so the voice engine can start 
    # speaking the first sentence instantly without waiting to buffer the whole paragraph!
    sentences = re.split(r'(?<=[.!?]) +', text.strip())
    for sentence in sentences:
        if sentence.strip():
            tts_queue.put(sentence.strip())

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
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.ret = False
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        if self.cap.isOpened():
            self.ret, self.frame = self.cap.read()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        
    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame
                
    def read(self):
        with self.lock:
            return self.ret, self.frame
            
    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()
        
    def isOpened(self):
        return self.cap.isOpened()

def tts_loop():
    global quit_flag, is_speaking
    
    # Initialize offline TTS engine
    try:
        engine = pyttsx3.init()
        # Make the voice sound a bit better
        voices = engine.getProperty('voices')
        if len(voices) > 1:
            engine.setProperty('voice', voices[1].id) # Usually female/better voice
        engine.setProperty('rate', 175)
    except Exception as e:
        print(f"Failed to initialize pyttsx3: {e}")
        engine = None

    while not quit_flag:
        try:
            text_to_speak = tts_queue.get(timeout=0.5)
            is_speaking = True
            
            if engine:
                try:
                    engine.say(text_to_speak)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS Error]: {e}")
            else:
                print(f"[Audio Disabled] Jarvis says: {text_to_speak}")
                
            is_speaking = False
        except queue.Empty:
            pass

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
                                tts_queue.put(sentence.strip())
                    elif buffer.endswith('.') or buffer.endswith('!') or buffer.endswith('?'):
                        tts_queue.put(buffer.strip())
                        buffer = ""
            
            # Flush any remaining text
            if buffer.strip():
                tts_queue.put(buffer.strip())
                
            print() # New line after generation
            
    except Exception as e:
        print(f"\nError communicating with Gemini: {e}")
        speak("I apologize, sir. I seem to be having trouble connecting to Google's servers.")

def main():
    global quit_flag, question_queue
    
    speak("Initializing protocols, sir. Please wait while I load the 3D vision systems. This may take a moment.")
    
    print("Loading 3D Depth Engine...")
    try:
        dist_engine = DistanceEngine({})
        free_space_engine = FreeSpaceEngine(dist_engine)
        depth_estimator = DepthEstimator({})
    except Exception as e:
        print(f"Warning: Could not load 3D Depth Engine. {e}")
        depth_estimator = None
        free_space_engine = None
        
    print("Loading Standard YOLO model...")
    yolo_model = YOLO('yolov8n.pt')
    print("Loading Custom Navigation model...")
    try:
        nav_model = YOLO('runs/detect/train-6/weights/best.pt')
        class_names = {
            0: 'pothole', 
            1: 'door', 
            2: 'door', 
            3: 'door', 
            4: 'sidewalk', 
            5: 'green light', 
            6: 'red light', 
            7: 'yellow light'
        }
    except Exception as e:
        print(f"Warning: Could not load custom navigation model. {e}")
        nav_model = None
    
    # --- INITIALIZE ADVANCED NAVIGATION MODULES ---
    print("Starting GPS Server...")
    start_gps_server(port=8081)
    
    risk_engine = RiskScoringEngine()
    hazard_db = HazardDatabase()
    route_optimizer = RouteOptimizer(hazard_db)
    
    cap = CameraFeed("http://172.19.85.215:8080/video")
    if not cap.isOpened():
        speak("Error, sir. I am unable to access the phone camera feed at that IP address.")
        return

    # Start audio listener thread
    t = threading.Thread(target=listen_loop, daemon=True)
    t.start()
    
    # Start TTS loop thread
    tts_thread = threading.Thread(target=tts_loop, daemon=True)
    tts_thread.start()
    
    speak("Systems online. I am scanning the area. Say 'Jarvis' if you need my assistance.")
    print("\n" + "="*50)
    print("SAY 'JARVIS' to ask a question, or press ENTER as a backup.")
    print("Type 'quit' and press ENTER to exit.")
    print("="*50 + "\n")
    
    last_warning_time = 0
    warning_cooldown = 4.0 
    
    # State tracking to avoid spamming the exact same warning
    last_spoken_obstacle = ""
    last_spoken_distance = 0 
    
    while not quit_flag:
        ret, frame = cap.read()
        if not ret:
            continue
            
        # Check if the user asked a question
        if not question_queue.empty():
            question = question_queue.get()
            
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
        results_standard = yolo_model(frame, verbose=False)
        results_nav = nav_model(frame, verbose=False) if nav_model else None
        
        height, width, _ = frame.shape
        screen_area = height * width
        
        obstacle_detected = False
        obstacle_location = "ahead"
        distance_steps = 0
        obstacle_type = "obstacle"
        
        # Combine boxes from both models
        all_boxes = []
        for result in results_standard:
            for box in result.boxes:
                all_boxes.append((box, "obstacle"))
                
        if results_nav:
            for result in results_nav:
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    obs_name = class_names.get(cls_id, "obstacle")
                    all_boxes.append((box, obs_name))
                    
        # --- Pre-calculate Depth for filtering ---
        raw_depth = None
        if depth_estimator:
            raw_depth = depth_estimator.estimate(frame)
        
        # --- PERCEPTUAL RISK SCORING ---
        highest_risk_score = 0
        
        for box, obs_type in all_boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
            box_area = (x2 - x1) * (y2 - y1)
            ratio = float(box_area / screen_area)
            
            # Anti-False-Positive Filter for Stairs using 3D Depth
            if obs_type == "stair" and raw_depth is not None:
                box_h = y2_i - y1_i
                margin = max(1, int(box_h * 0.1))
                
                if y1_i + margin < raw_depth.shape[0] and y2_i - margin >= 0:
                    top_region = raw_depth[y1_i:y1_i+margin, x1_i:x2_i]
                    bottom_region = raw_depth[y2_i-margin:y2_i, x1_i:x2_i]
                    
                    if top_region.size > 0 and bottom_region.size > 0:
                        top_depth = np.median(top_region)
                        bottom_depth = np.median(bottom_region)
                        
                        # If difference is small, it's a flat vertical wall (e.g. fence), skip it!
                        if bottom_depth - top_depth < 15:
                            continue
            
            # If object is > 5% of screen, we calculate steps
            if ratio > 0.05:
                # Approximation formula for steps
                steps = int(1.5 / math.sqrt(ratio))
                
                if steps <= 4: # Only warn if 4 steps or closer
                    # Determine position and actionable command
                    center_x = (x1 + x2) / 2
                    if center_x < width * 0.33:
                        temp_location = "on your left"
                        temp_command = "Move right"
                    elif center_x > width * 0.66:
                        temp_location = "on your right"
                        temp_command = "Move left"
                    else:
                        temp_location = "directly ahead"
                        temp_command = "Stop"
                        
                    # Calculate Risk Score
                    risk_score = risk_engine.calculate_risk(obs_type, steps, temp_location)
                    
                    if risk_score > highest_risk_score:
                        highest_risk_score = risk_score
                        obstacle_detected = True
                        distance_steps = steps
                        obstacle_type = obs_type
                        obstacle_location = temp_location
                        nav_command = temp_command
                        
        # Log the highest risk item to the hazard database if severe
        if highest_risk_score >= 70:
            hazard_db.log_hazard(obstacle_type, highest_risk_score)

        # --- 3D Depth Engine (Generic Obstacles & Walls) ---
        if not obstacle_detected and raw_depth is not None and free_space_engine:
            corridors = free_space_engine.estimate(raw_depth)
            if corridors:
                wall = corridors.get("wall_geometry", {})
                # Check for Wall First
                if wall.get("detected", False):
                    wall_steps = free_space_engine.dist_engine.calculate_safe_forward_steps(wall.get("distance_meters", 999))
                    if wall_steps <= 4:
                        obstacle_detected = True
                        obstacle_type = "Wall"
                        obstacle_location = "directly ahead"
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
                                obstacle_location = "on your left"
                                nav_command = "Move right"
                            elif direction == "RIGHT":
                                obstacle_location = "on your right"
                                nav_command = "Move left"
                            else:
                                obstacle_location = "directly ahead"
                                nav_command = "Stop"
                            break
        if obstacle_detected:
            current_time = time.time()
            # Only warn if it's been 4 seconds AND it's a new/different obstacle, 
            # OR if it's been 10 seconds (long cooldown for the same obstacle)
            is_new_obstacle = (obstacle_type != last_spoken_obstacle or distance_steps != last_spoken_distance)
            
            if (current_time - last_warning_time > warning_cooldown and is_new_obstacle) or (current_time - last_warning_time > 10.0):
                step_word = "step" if distance_steps == 1 else "steps"
                speak(f"Sir, {nav_command}. {obstacle_type.capitalize()} {obstacle_location}, {distance_steps} {step_word} away.")
                
                last_warning_time = time.time()
                last_spoken_obstacle = obstacle_type
                last_spoken_distance = distance_steps
                
        # Display the frame for sighted users
        annotated_frame = results_standard[0].plot()
        
        # Draw custom detections manually in red so they show up over the standard frame
        if results_nav:
            for box in results_nav[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0].item())
                obs_name = class_names.get(cls_id, "Unknown").capitalize()
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(annotated_frame, obs_name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                
        cv2.imshow("Jarvis View", annotated_frame)
        cv2.waitKey(1)
                
        time.sleep(0.05)

    cap.release()
    cv2.destroyAllWindows()
    speak("Shutting down. Goodbye, sir.")

if __name__ == "__main__":
    main()
