import cv2
import threading
import time
from .frame_buffer import LatestFrameBuffer

class CameraThread:
    def __init__(self, config):
        self.index = config.get('index', 0)
        self.width = config.get('width', 640)
        self.height = config.get('height', 480)
        self.fps = config.get('fps', 30)
        
        self.buffer = LatestFrameBuffer()
        self.running = False
        self.thread = None
        self.cap = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()

    def get_latest_frame(self):
        return self.buffer.get()

    def _capture_loop(self):
        self.cap = cv2.VideoCapture(self.index)
        if not self.cap.isOpened():
            print(f"[VISION] Failed to open camera index {self.index}")
            self.running = False
            return
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.buffer.put(frame)
            else:
                # If frame drops, sleep briefly
                time.sleep(0.01)
