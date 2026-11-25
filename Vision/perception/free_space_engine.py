import numpy as np
import cv2
import os
import sys

# Import shared config manager
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)
from config_manager import load_config, get_active_profile

class FreeSpaceEngine:
    def __init__(self, distance_engine, config=None, mode=None):
        self.dist_engine = distance_engine
        if config is None:
            config = {}
        file_cfg = load_config()
        profile = get_active_profile(file_cfg, mode)
        merged = {**profile, **file_cfg, **config}

        # Walking-relevant distances loaded from profile/config.json:
        self.clear_corridor_dist = float(config.get("clear_corridor_distance_meters", profile.get("clear_corridor_distance_meters", merged.get("clear_corridor_distance_meters", 5.0))))
        self.wall_dist_threshold = float(config.get("wall_distance_meters", profile.get("wall_distance_meters", merged.get("wall_distance_meters", 4.0))))

    def update_profile(self, profile):
        """Update runtime thresholds when mode switches."""
        if profile:
            if "clear_corridor_distance_meters" in profile:
                self.clear_corridor_dist = float(profile["clear_corridor_distance_meters"])
            if "wall_distance_meters" in profile:
                self.wall_dist_threshold = float(profile["wall_distance_meters"])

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
            
            # In metric depth, lower = closer.
            # Use 5th percentile of depth to find nearest obstacle while ignoring isolated noise/pothole spikes.
            p5_depth = np.percentile(region, 5)
            
            # Convert raw model meters to scaled meters via DistanceEngine.raw_depth_to_meters
            scaled_dist = self.dist_engine.raw_depth_to_meters(p5_depth)
            
            # Compare scaled meters against walking clear corridor threshold (5.0m)
            if scaled_dist > self.clear_corridor_dist:
                return 999.0
                
            return scaled_dist

        # Get raw meters
        raw_left = get_nearest_distance_meters(left_region)
        raw_center = get_nearest_distance_meters(center_region)
        raw_right = get_nearest_distance_meters(right_region)
        
        # Smooth and calculate safe steps
        sm_left = self.dist_engine.smooth_distance("corridor_left", raw_left)
        sm_center = self.dist_engine.smooth_distance("corridor_center", raw_center)
        sm_right = self.dist_engine.smooth_distance("corridor_right", raw_right)

        # Geometric Wall Detection
        # If all 3 corridors are blocked within wall_dist_threshold (4.0m) at roughly the same distance, it's a continuous wall
        dists = [sm_left, sm_center, sm_right]
        wall_detected = False
        wall_distance = 999.0
        
        if all(d <= self.wall_dist_threshold for d in dists): # all corridors blocked within 4.0m
            avg_dist = sum(dists) / 3.0
            variance = sum((d - avg_dist)**2 for d in dists) / 3.0
            
            # If variance is low (e.g., < 0.5m^2), the surface is relatively flat/continuous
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
