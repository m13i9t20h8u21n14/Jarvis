import pyaudio

class MicrophoneStream:
    def __init__(self, rate=16000, chunk=480):
        self.rate = rate
        self.chunk = chunk
        self.format = pyaudio.paInt16
        self.channels = 1
        self.pa = pyaudio.PyAudio()
        self.stream = None

    def start(self):
        if self.stream is None:
            self.stream = self.pa.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk
            )

    def stop(self):
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

    def read(self):
        if self.stream is not None and self.stream.is_active():
            try:
                return self.stream.read(self.chunk, exception_on_overflow=False)
            except IOError:
                return b'\x00' * (self.chunk * 2)
        return None

    def cleanup(self):
        self.stop()
        self.pa.terminate()
