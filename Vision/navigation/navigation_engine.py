class NavigationEngine:
    def __init__(self, config):
        step_config = config.get('steps', {})
        self.critical_steps = step_config.get('critical_distance_steps', 1)
        
    def process(self, corridor_data):
        """
        Takes the output of FreeSpaceEngine:
        {
            "LEFT": {"distance_meters": X, "safe_steps": Y},
            "CENTER": {...},
            "RIGHT": {...}
        }
        Returns the safest direction and the maximum safe steps.
        """
        if not corridor_data:
            return {"recommended_direction": "NONE", "max_safe_steps": 0, "stop_required": False}

        left = corridor_data.get("LEFT", {}).get("safe_steps", 0)
        center = corridor_data.get("CENTER", {}).get("safe_steps", 0)
        right = corridor_data.get("RIGHT", {}).get("safe_steps", 0)
        
        # If all paths are critically blocked
        if left <= self.critical_steps and center <= self.critical_steps and right <= self.critical_steps:
            return {
                "recommended_direction": "NONE",
                "max_safe_steps": max(left, center, right),
                "stop_required": True
            }
            
        # Determine safest direction
        # Prefer CENTER if it's generally safe (e.g., >= 5 steps) or if it's the max
        if center >= left and center >= right:
            best_dir = "CENTER"
            max_steps = center
        elif left > center and left >= right:
            best_dir = "LEFT"
            max_steps = left
        else:
            best_dir = "RIGHT"
            max_steps = right
            
        return {
            "recommended_direction": best_dir,
            "max_safe_steps": max_steps,
            "stop_required": False
        }
