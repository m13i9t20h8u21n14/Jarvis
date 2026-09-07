from faster_whisper import WhisperModel
import numpy as np

class WhisperEngine:
    def __init__(self, model_size="tiny.en", device="cuda"):
        print(f"[VISION] Loading Whisper: {model_size} on {device}")
        self.model = WhisperModel(model_size, device=device, compute_type="float16")
        
    def transcribe(self, audio_bytes, sample_rate=16000):
        if not audio_bytes:
            return ""
            
        # Convert raw PCM16 bytes to float32 numpy array normalized to [-1, 1]
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        
        segments, info = self.model.transcribe(audio_np, beam_size=1, vad_filter=False, language="en", initial_prompt="Vision")
        text = " ".join([segment.text for segment in segments]).strip()
        return text
