import numpy as np
import cv2

class FreeSpaceEngine:
    def __init__(self, distance_engine):
        self.dist_engine = distance_engine

    def estimate(self, processed_depth):
        """
        Analyzes the physical walking corridor (lower half of screen)
        and determines the nearest physical obstacle distance in meters for LEFT, CENTER, RIGHT.
        """
        if processed_depth is None:
            return None
            
        h, w = processed_depth.shape
        
        # Analyze corridors (lower 60% of the screen where path is)
        lower_section = processed_depth[int(h*0.4):h, :]
        lh, lw = lower_section.shape
        
        w1, w2 = lw // 3, (lw // 3) * 2
        
        left_region = lower_section[:, :w1]
        center_region = lower_section[:, w1:w2]
        right_region = lower_section[:, w2:]
        
        def get_nearest_distance_meters(region):
            if region.size == 0:
                return 999.0
            
            # Use 95th percentile of depth (higher depth = closer) to ignore isolated noise spikes
            p95_depth = np.percentile(region, 95)
            
            # If the closest object is extremely far (depth value < 50), treat as clear
            if p95_depth < 50:
                return 999.0
                
            return self.dist_engine.raw_depth_to_meters(p95_depth)

        # Get raw meters
        raw_left = get_nearest_distance_meters(left_region)
        raw_center = get_nearest_distance_meters(center_region)
        raw_right = get_nearest_distance_meters(right_region)
        
        # Smooth and calculate safe steps
        sm_left = self.dist_engine.smooth_distance("corridor_left", raw_left)
        sm_center = self.dist_engine.smooth_distance("corridor_center", raw_center)
        sm_right = self.dist_engine.smooth_distance("corridor_right", raw_right)

        # Geometric Wall Detection
        # If all 3 corridors are blocked at roughly the same distance, it's likely a continuous wall
        dists = [sm_left, sm_center, sm_right]
        wall_detected = False
        wall_distance = 999.0
        
        if all(d < 9.0 for d in dists): # all corridors blocked within 9m
            avg_dist = sum(dists) / 3.0
            variance = sum((d - avg_dist)**2 for d in dists) / 3.0
            
            # If variance is low (e.g., < 0.25m^2), the surface is relatively flat/continuous
            if variance < 0.5:
                wall_detected = True
                wall_distance = min(dists) # use the closest point of the wall

        return {
            "LEFT": {
                "distance_meters": sm_left,
                "safe_steps": self.dist_engine.calculate_safe_forward_steps(sm_left)
            },
            "CENTER": {
                "distance_meters": sm_center,
                "safe_steps": self.dist_engine.calculate_safe_forward_steps(sm_center)
            },
            "RIGHT": {
                "distance_meters": sm_right,
                "safe_steps": self.dist_engine.calculate_safe_forward_steps(sm_right)
            },
            "wall_geometry": {
                "detected": wall_detected,
                "distance_meters": wall_distance
            }
        }
