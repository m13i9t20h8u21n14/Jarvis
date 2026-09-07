import threading
import time
from voice.microphone import MicrophoneStream
from voice.vad import VoiceActivityDetector
from voice.whisper_engine import WhisperEngine
from voice.intent_router import IntentRouter
from voice.conversation_manager import ConversationManager

class VoiceController:
    def __init__(self, object_worker, vlm_worker, ocr_worker, speech):
        self.obj_worker = object_worker
        self.vlm_worker = vlm_worker
        self.ocr_worker = ocr_worker
        self.speech = speech
        
        self.mic = MicrophoneStream()
        self.vad = VoiceActivityDetector()
        self.whisper = None # lazy load
        self.router = IntentRouter()
        self.context = ConversationManager()
        
        self.listening_mode = False
        self.running = False
        self.thread = None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
        self.mic.cleanup()
        
    def set_listening(self, is_listening):
        if is_listening and not self.listening_mode:
            self.mic.start()
        elif not is_listening and self.listening_mode:
            self.mic.stop()
        self.listening_mode = is_listening

    def _loop(self):
        audio_buffer = bytearray()
        silence_frames = 0
        speaking = False
        
        while self.running:
            if not self.listening_mode:
                time.sleep(0.05)
                continue
                
            # Lazy load whisper on first listen
            if self.whisper is None:
                self.whisper = WhisperEngine()
                
            chunk = self.mic.read()
            if chunk is None or len(chunk) == 0:
                time.sleep(0.01)
                continue
                
            is_speech = self.vad.is_speech(chunk)
            
            if is_speech:
                if not speaking:
                    speaking = True
                    audio_buffer = bytearray()
                audio_buffer.extend(chunk)
                silence_frames = 0
            elif speaking:
                audio_buffer.extend(chunk)
                silence_frames += 1
                
                # Stop if silence > 0.30s (approx 10 frames of 30ms)
                if silence_frames > 10:
                    speaking = False
                    audio_copy = bytes(audio_buffer)
                    threading.Thread(target=self._process_audio, args=(audio_copy,), daemon=True).start()
                    audio_buffer = bytearray()
                    
    def _process_audio(self, audio_bytes):
        text = self.whisper.transcribe(audio_bytes)
        if not text:
            return
            
        print(f"[VOICE] User: \"{text}\"")
        resolved_text = self.context.resolve_pronoun(text)
        
        intent, data = self.router.route(resolved_text)
        
        if intent == "IGNORE":
            return
            
        print(f"[VOICE] Intent mapped to: {intent}")
        
        # Route logic
        if intent == "STOP":
            self.speech.speak("Stopping.", is_emergency=True)
            return
            
        elif intent == "SCENE_QUERY":
            self.vlm_worker.trigger("DESCRIBE_SCENE")
            
        elif intent == "COLOR_QUERY" or intent == "ACTION_QUERY":
            self.vlm_worker.trigger("DESCRIBE_CLOSEST_OBJECT")
            
        elif intent == "OBJECT_QUERY":
            objects = self.obj_worker.scene_state.get_objects()
            if objects:
                best = min(objects, key=lambda x: x.distance if x.distance else 999)
                self.speech.speak(f"That's a {best.label}.", is_emergency=False)
                self.context.update_subject(best.track_id, best.label)
            else:
                self.speech.speak("I don't see any distinct objects in front of you.")
            
        elif intent == "LOCATION_QUERY":
            target = data.get("target", "").lower()
            objects = self.obj_worker.scene_state.get_objects()
            found = [o for o in objects if target in o.label.lower()]
            if found:
                best = min(found, key=lambda x: x.distance if x.distance else 999)
                dist_str = f"about {best.distance:.1f} meters" if best.distance else "at an unknown distance"
                self.speech.speak(f"The {best.label} is {best.position}, {dist_str}.")
                self.context.update_subject(best.track_id, best.label)
            else:
                self.speech.speak(f"I don't see a {target} right now.")
                
        elif intent == "DISTANCE_QUERY":
            objects = self.obj_worker.scene_state.get_objects()
            if objects:
                best = min(objects, key=lambda x: x.distance if x.distance else 999)
                if best.distance:
                    self.speech.speak(f"The nearest object is a {best.label} at {best.distance:.1f} meters.")
                else:
                    self.speech.speak("I'm not sure how far the nearest object is.")
                self.speech.speak("I don't see any obstacles.")
                
        elif intent == "READ_QUERY":
            self.ocr_worker.trigger("READ_TEXT")
            
        elif intent == "DOCUMENT_QUERY":
            self.ocr_worker.trigger("READ_DOCUMENT")
            
        elif intent == "CONTINUE_QUERY":
            self.ocr_worker.trigger("CONTINUE")
                
        else:
            # General question -> VLM
            self.vlm_worker.trigger("GENERAL_QUERY", resolved_text)
