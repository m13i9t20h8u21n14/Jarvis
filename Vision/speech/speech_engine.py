import pyttsx3
import threading
import time
import queue

class SpeechEngine:
    def __init__(self, config):
        self.cooldown = config.get('cooldown_sec', 3.0)
        self.emergency_interrupt = config.get('emergency_interrupt', True)
        self.message_queue = queue.Queue()
        self.running = False
        self.thread = None
        self.last_spoken_time = 0.0
        self.last_message = ""
        self.engine = None
        self.abort_current_speech = False

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._speech_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.message_queue.put(("STOP_THREAD", False))
        if self.thread:
            self.thread.join(timeout=2.0)

    def speak(self, message, is_emergency=False):
        now = time.time()
        
        if message == self.last_message and (now - self.last_spoken_time) < self.cooldown:
            return
            
        if is_emergency and self.emergency_interrupt:
            with self.message_queue.mutex:
                self.message_queue.queue.clear()
            # Signal the running pyttsx3 to abort mid-sentence
            self.abort_current_speech = True
            self.message_queue.put((message, True))
            return
            
        if (now - self.last_spoken_time) > self.cooldown or message != self.last_message:
            self.message_queue.put((message, False))

    def _speech_loop(self):
        # Must initialize COM in background threads for SAPI5
        import pythoncom
        pythoncom.CoInitialize()
        
        self.engine = pyttsx3.init()
        rate = self.engine.getProperty('rate')
        self.engine.setProperty('rate', rate - 30)
        
        while self.running:
            try:
                msg, is_emergency = self.message_queue.get(timeout=0.1)
                if msg == "STOP_THREAD":
                    break
                    
                self.last_message = msg
                self.last_spoken_time = time.time()
                
                self.engine.say(msg)
                self.engine.runAndWait()
            except queue.Empty:
                pass
            except Exception as e:
                print(f"[TTS Error] {e}")
