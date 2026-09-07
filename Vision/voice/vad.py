import webrtcvad

class VoiceActivityDetector:
    def __init__(self, aggressiveness=2):
        self.vad = webrtcvad.Vad(aggressiveness)
        
    def is_speech(self, audio_chunk, sample_rate=16000):
        # audio_chunk must be 10, 20, or 30 ms. For 16000Hz, 480 frames = 30ms.
        # Each frame is 2 bytes (16-bit) => 960 bytes
        if len(audio_chunk) == 960:
            return self.vad.is_speech(audio_chunk, sample_rate)
        return False
