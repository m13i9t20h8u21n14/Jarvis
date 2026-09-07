class RiskScoringEngine:
    def __init__(self):
        # Base risk by object category
        self.base_risks = {
            "stair": 90,           # Ascending/descending stairs are severe hazards if not careful
            "pothole": 85,
            "sidewalk crack": 40,
            "footpath": 0,         # Safe to walk on
            "obstacle": 60,        # Generic standard obstacles
            "Wall": 80,
            "Large structure": 75
        }
        
    def calculate_risk(self, object_type, distance_steps, location):
        """
        Calculates a Perceptual Priority Score (0-100).
        Higher score = more dangerous, should be announced first.
        """
        # 1. Start with base risk based on what the object is
        base = self.base_risks.get(object_type, 50)
        
        # 2. Modify based on distance (closer = exponentially more dangerous)
        if distance_steps <= 1:
            dist_multiplier = 1.5
        elif distance_steps == 2:
            dist_multiplier = 1.2
        elif distance_steps == 3:
            dist_multiplier = 0.9
        elif distance_steps >= 4:
            dist_multiplier = 0.5
        else:
            dist_multiplier = 1.0
            
        # 3. Modify based on trajectory (is it directly in our path?)
        if location == "directly ahead":
            traj_multiplier = 1.3
        else:
            traj_multiplier = 0.7 # Off to the side is less critical
            
        final_score = base * dist_multiplier * traj_multiplier
        
        # Cap at 100
        return min(100.0, final_score)
