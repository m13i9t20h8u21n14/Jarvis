import cv2
import numpy as np

class ImageQualityChecker:
    def __init__(self, blur_threshold=15.0, dark_threshold=15.0, bright_threshold=240.0):
        self.blur_threshold = blur_threshold
        self.dark_threshold = dark_threshold
        self.bright_threshold = bright_threshold

    def check(self, frame):
        if frame is None:
            return {"usable": False, "reason": "No frame", "low_light_score": 0.0}

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        blur_val = cv2.Laplacian(gray, cv2.CV_64F).var()
        is_blurry = blur_val < self.blur_threshold

        mean_brightness = np.mean(gray)
        is_too_dark = mean_brightness < self.dark_threshold
        is_too_bright = mean_brightness > self.bright_threshold

        usable = not (is_blurry or is_too_dark or is_too_bright)
        
        reason = []
        if is_blurry: reason.append("Blurry")
        if is_too_dark: reason.append("Too Dark")
        if is_too_bright: reason.append("Too Bright")

        # low_light_score: 1.0 = pitch black (0 brightness), 0.0 = well lit (>= 100 brightness)
        low_light_score = max(0.0, min(1.0, (100.0 - mean_brightness) / 100.0))

        return {
            "usable": usable,
            "reason": ", ".join(reason) if reason else "Good",
            "blur_val": blur_val,
            "brightness": mean_brightness,
            "low_light_score": low_light_score
        }
