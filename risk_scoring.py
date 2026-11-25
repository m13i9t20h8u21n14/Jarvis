class RiskScoringEngine:
    def __init__(self):
        self.base_risks = {
            "car": 100,            # High speed moving hazard
            "truck": 100,
            "bus": 100,
            "motorcycle": 95,
            "bicycle": 85,
            "person": 75,
            "stairs down": 95,     # Critical drop-off / descending stairs hazard
            "stairs up": 80,       # Ascending stairs hazard
            "stair": 90,           # Ascending/descending stairs are severe hazards if not careful
            "pothole": 85,
            "sidewalk crack": 40,
            "footpath": 0,         # Safe to walk on
            "obstacle": 60,        # Generic standard obstacles
            "Wall": 70,            # Lowered slightly so cars take priority
            "Large structure": 65,
            "bench": 55,
            "dog": 60,
            "cat": 40,
            "fire hydrant": 50,
            "door": 30,
            "sidewalk": 0,
            "Path Blocked": 80
        }
        
    def calculate_risk(self, object_type, distance_steps, location):
        """
        Calculates a Perceptual Priority Score (0-100).
        Higher score = more dangerous, should be announced first.
        """
        # 1. Start with base risk based on what the object is
        base = self.base_risks.get(object_type, 40)

        # Track unknown object types for warning
        if object_type not in self.base_risks:
            print(f"[RiskScoring WARNING] Unknown object type '{object_type}'. Using fallback base of 40.")

        # 2. Modify based on distance (closer = exponentially more dangerous)
        if distance_steps <= 1:
            dist_multiplier = 2.0
        elif distance_steps == 2:
            dist_multiplier = 1.2
        elif distance_steps == 3:
            dist_multiplier = 0.9
        elif distance_steps >= 4:
            dist_multiplier = 0.5
        else:
            dist_multiplier = 1.0

        # For vehicles, maintain at least 1.0 (never below)
        if object_type in ['car', 'truck', 'bus', 'motorcycle']:
            dist_multiplier = max(1.0, dist_multiplier)

        # 3. Modify based on trajectory (is it directly in our path?)
        if location == "ahead":
            traj_multiplier = 1.3
        elif location in ("left", "right"):
            traj_multiplier = 0.8
        else:
            traj_multiplier = 1.0

        final_score = base * dist_multiplier * traj_multiplier

        return final_score
