import cv2
import numpy as np

class DepthProcessor:
    def __init__(self, config):
        self.calibration = config.get('calibration', {})
        
    def process(self, raw_depth):
        if raw_depth is None:
            return None
            
        # Normalize it to 0-255 (Higher value = closer object)
        depth_norm = cv2.normalize(raw_depth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Spatial smoothing to reduce noise
        depth_smoothed = cv2.medianBlur(depth_norm, 5)
        
        return depth_smoothed
        
    def get_approx_metric(self, relative_depth_val):
        # A placeholder for mapping relative 0-255 to approximate meters
        if relative_depth_val == 0:
            return 999.0 # very far
            
        k = 100.0
        return max(0.2, k / max(1, relative_depth_val))
