import threading

class LatestFrameBuffer:
    def __init__(self):
        self.frame = None
        self.lock = threading.Lock()
        
    def put(self, frame):
        with self.lock:
            self.frame = frame
            
    def get(self):
        with self.lock:
            return self.frame
