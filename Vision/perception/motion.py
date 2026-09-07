import numpy as np

class MotionDetector:
    def __init__(self):
        self.prev_depth = None
        
    def detect(self, current_depth):
        if current_depth is None:
            return False
            
        approaching = False
        if self.prev_depth is not None:
            diff = current_depth.astype(int) - self.prev_depth.astype(int)
            if np.mean(diff) > 20: 
                approaching = True
                
        self.prev_depth = current_depth.copy()
        return approaching
