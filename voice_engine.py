import os
import sys
import threading
import time
import queue
import numpy as np
import collections

try:
    import sounddevice as sd
    # We will import faster_whisper later to prevent CUDA DLL conflicts with PyTorch!
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("Warning: sounddevice not installed. Voice features will be disabled.")

class VoiceEngine:
    def __init__(self, wake_word="computer"):
        self.wake_word = wake_word
        self.model = None
        self.running = False
        self.samplerate = 16000
        self.q = queue.Queue()
        
    def setup(self):
        if not WHISPER_AVAILABLE:
            return False
            
        print("\nLoading Whisper Neural Voice Model (base.en)...")
        try:
            from faster_whisper import WhisperModel
            # "base.en" is tiny (140MB) but has ChatGPT-level human accuracy for English
            # Since you have a GPU, we will run it on CUDA for lightning-fast sub-second transcription!
            self.model = WhisperModel("base.en", device="cuda", compute_type="float16")
            print("Whisper Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Failed to load Whisper model: {e}")
            return False

    def start_listening_for_wakeword(self, callback):
        if not self.setup():
            return

        self.running = True
        
        def listen_thread():
            print(f"\nWhisper Voice Engine Online. Listening for '{self.wake_word}'...")
            
            # Simple VAD (Voice Activity Detection) logic
            audio_buffer = []
            is_recording = False
            silence_frames = 0
            
            def audio_callback(indata, frames, time_info, status):
                if status:
                    print(status)
                    
                # Calculate volume energy
                volume_norm = np.linalg.norm(indata) * 10
                
                # If someone is speaking (lowered threshold so it hears quiet voices)
                if volume_norm > 0.2:
                    nonlocal is_recording, silence_frames, audio_buffer
                    is_recording = True
                    silence_frames = 0
                    audio_buffer.append(indata.copy())
                elif is_recording:
                    silence_frames += 1
                    audio_buffer.append(indata.copy())
                    
                    # If they stopped speaking for about 0.5 seconds (1 frame of 8000 samples at 16kHz)
                    if silence_frames >= 1:
                        audio_data = np.concatenate(audio_buffer).flatten()
                        audio_buffer = []
                        is_recording = False
                        silence_frames = 0
                        
                        # Only process if the audio chunk is at least 1 second long
                        if len(audio_data) > self.samplerate * 1:
                            self.q.put(audio_data)

            with sd.InputStream(samplerate=self.samplerate, blocksize=8000, 
                              device=None, dtype='float32', channels=1, 
                              callback=audio_callback):
                
                while self.running:
                    try:
                        # Grab completed sentences from the VAD queue
                        audio_data = self.q.get(timeout=1.0)
                        
                        # Transcribe perfectly using Whisper
                        segments, _ = self.model.transcribe(audio_data, language="en")
                        text = " ".join([segment.text for segment in segments]).strip()
                        
                        if text:
                            print(f"[Whisper Heard]: {text}")
                            
                            if self.wake_word in text.lower():
                                callback(text)
                                
                    except queue.Empty:
                        pass
                                
        threading.Thread(target=listen_thread, daemon=True).start()

    def listen_for_command(self, timeout=5):
        """
        Since Whisper buffers by silence inherently, we can just grab the next sentence 
        from the queue. We wait up to `timeout` seconds for the user to speak.
        """
        if not self.running: 
            return ""
            
        print("\nListening for your command...")
        
        # Clear old audio in queue
        while not self.q.empty():
            self.q.get_nowait()
            
        try:
            audio_data = self.q.get(timeout=timeout)
            segments, _ = self.model.transcribe(audio_data, language="en")
            text = " ".join([segment.text for segment in segments]).strip()
            return text
        except queue.Empty:
            print("No command heard.")
            return ""
