import cv2
import numpy as np

class Visualizer:
    def __init__(self):
        self.enabled = False
        
    def toggle(self):
        self.enabled = not self.enabled
        
    def draw(self, frame, depth_map, free_space, nav_result, fps):
        if not self.enabled or frame is None:
            return frame
            
        display = frame.copy()
        
        state = nav_result.get("state", "UNKNOWN")
        direction = nav_result.get("recommended_direction", "NONE")
        
        cv2.putText(display, f"State: {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(display, f"Dir: {direction}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display, f"FPS: {fps:.1f}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        if free_space is not None:
            green_mask = np.zeros_like(display)
            green_mask[:, :, 1] = free_space
            display = cv2.addWeighted(display, 0.7, green_mask, 0.3, 0)
            
        return display
