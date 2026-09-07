import cv2
import numpy as np

class LowLightEnhancer:
    def __init__(self, config=None):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        # Precompute gamma correction lookup table
        self.gamma = 0.6
        self.lookUpTable = np.empty((1,256), np.uint8)
        for i in range(256):
            self.lookUpTable[0,i] = np.clip(pow(i / 255.0, self.gamma) * 255.0, 0, 255)

    def enhance(self, frame, low_light_score):
        """
        Applies enhancement only if the scene is dark.
        low_light_score is 0 (bright) to 1 (very dark).
        """
        if low_light_score < 0.3:
            return frame # Bypass enhancement for bright scenes
            
        # Apply Gamma Correction
        enhanced = cv2.LUT(frame, self.lookUpTable)
        
        # Apply CLAHE on the L channel of LAB color space
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L-channel
        cl = self.clahe.apply(l)
        
        # Merge back
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        return enhanced
