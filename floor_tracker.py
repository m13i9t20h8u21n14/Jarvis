import cv2
import numpy as np

class FloorTracker:
    def __init__(self, hue_tol=20, sat_tol=50, val_tol=50):
        self.hue_tol = hue_tol
        self.sat_tol = sat_tol
        self.val_tol = val_tol
        self.kernel = np.ones((9, 9), np.uint8)

    def process_frame(self, frame):
        """
        Analyzes the floor right in front of the user and segments it.
        Returns the overlay mask (the 'green carpet') and the highest Y point of the safe path.
        """
        height, width = frame.shape[:2]
        
        # 1. Define the "Safe Floor Reference Patch" (Right at the user's feet)
        y_start = int(height * 0.85) # Bottom 15%
        y_end = height
        x_start = int(width * 0.40)
        x_end = int(width * 0.60)
        
        # 2. Convert frame to HSV
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Extract the patch
        patch = hsv_frame[y_start:y_end, x_start:x_end]
        
        if patch.size == 0:
            return None, height
            
        # 3. Calculate median color of the safe floor
        median_h = np.median(patch[:, :, 0])
        median_s = np.median(patch[:, :, 1])
        median_v = np.median(patch[:, :, 2])
        
        # 4. Create tolerances
        lower_bound = np.array([
            max(0, median_h - self.hue_tol),
            max(0, median_s - self.sat_tol),
            max(0, median_v - self.val_tol)
        ], dtype=np.uint8)
        
        upper_bound = np.array([
            min(179, median_h + self.hue_tol),
            min(255, median_s + self.sat_tol),
            min(255, median_v + self.val_tol)
        ], dtype=np.uint8)
        
        # 5. Segment the floor
        mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
        
        # Clean up noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        
        # 6. Find the main floor contour (the one touching our feet)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        safe_floor_mask = np.zeros_like(mask)
        highest_y = height
        
        if contours:
            # We want the largest contour that intersects the bottom of the screen
            valid_contours = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                # If it touches the bottom 10% of the screen, it's connected to our feet
                if y + h >= height * 0.90:
                    valid_contours.append(cnt)
                    
            if valid_contours:
                # Get the largest one
                main_contour = max(valid_contours, key=cv2.contourArea)
                
                # Draw it solid on the mask
                cv2.drawContours(safe_floor_mask, [main_contour], -1, 255, -1)
                
                # Find how far forward we can walk (highest point on the screen, min Y)
                x, y, w, h = cv2.boundingRect(main_contour)
                highest_y = y
                
        return safe_floor_mask, highest_y
