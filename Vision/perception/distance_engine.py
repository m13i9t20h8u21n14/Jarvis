import math

class DistanceEngine:
    def __init__(self, config):
        step_config = config.get('steps', {})
        self.step_length = step_config.get('step_length_meters', 0.75)
        self.alpha = step_config.get('distance_smoothing_alpha', 0.3)
        self.safety_margin = step_config.get('safety_margin_meters', 0.75)
        
        # Track historical distances for objects by some ID or key
        # We will use this specifically for tracked objects, or generic directional channels
        self.history = {}

    def raw_depth_to_meters(self, depth_val):
        """
        Calibrated approximation for Depth Anything V2 relative output.
        Maps 0-255 depth values to approximate metric distance.
        """
        # Lower value in depth map = further away usually, but we invert it in main.
        # Assuming our previous logic: distance = max(0.1, (255.0 - depth_val) / 50.0)
        return max(0.1, (255.0 - depth_val) / 50.0)

    def smooth_distance(self, key, current_meters):
        """
        Applies EMA smoothing to the distance to prevent bouncing step counts.
        """
        if current_meters is None:
            return None
            
        if key not in self.history:
            self.history[key] = current_meters
            return current_meters
            
        prev_meters = self.history[key]
        smoothed = self.alpha * current_meters + (1.0 - self.alpha) * prev_meters
        self.history[key] = smoothed
        return smoothed

    def meters_to_steps(self, distance_meters):
        """
        Converts meters to practical, human-centric steps.
        """
        if distance_meters is None:
            return None
        return int(round(distance_meters / self.step_length))

    def calculate_safe_forward_steps(self, distance_meters):
        """
        Calculates how many steps the user can walk before hitting the safety margin.
        """
        if distance_meters is None:
            return 999 # effectively clear
            
        safe_dist = max(0.0, distance_meters - self.safety_margin)
        return self.meters_to_steps(safe_dist)
