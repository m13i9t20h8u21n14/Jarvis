import math
import os
import sys
import numpy as np

# Import shared config manager
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)
from config_manager import load_config, get_active_profile

class DistanceEngine:
    def __init__(self, config=None, mode=None):
        if config is None:
            config = {}
        file_cfg = load_config()
        profile = get_active_profile(file_cfg, mode)

        # Merge profile defaults, file config, and caller overrides
        merged = {**profile, **file_cfg, **config}

        self.depth_scale = float(config.get('depth_scale', profile.get('depth_scale', merged.get('depth_scale', 1.0))))
        step_config = merged.get('steps', {})
        self.step_length = float(merged.get('step_length_meters', step_config.get('step_length_meters', 0.75)))
        self.alpha = step_config.get('distance_smoothing_alpha', 0.3)
        self.safety_margin = step_config.get('safety_margin_meters', 0.75)
        
        # Track historical distances for objects by some ID or key
        # We will use this specifically for tracked objects, or generic directional channels
        self.history = {}

    def update_profile(self, profile):
        """Update runtime thresholds when mode switches."""
        if profile and 'depth_scale' in profile:
            self.depth_scale = float(profile['depth_scale'])

    def set_step_length(self, step_length_meters):
        """Update user calibrated step length (meters) for all distance-to-step conversions."""
        self.step_length = float(step_length_meters)

    def validate_depth_map(self, depth_map):
        """
        Validates a depth map at the DistanceEngine boundary.
        Ensures dtype is float32/float64 (not legacy uint8) and values are in [0.0, 100.0] meters.
        """
        assert isinstance(depth_map, np.ndarray), (
            f"[DistanceEngine Boundary Error] Expected np.ndarray, got {type(depth_map).__name__}"
        )
        assert depth_map.dtype in (np.float32, np.float64, np.float16), (
            f"[DistanceEngine Boundary Error] Expected floating-point depth map, got {depth_map.dtype}. "
            "Metric depth must be float32 in meters, not legacy uint8."
        )
        assert np.all(np.isfinite(depth_map)), (
            "[DistanceEngine Boundary Error] Depth map contains NaN or Inf values."
        )
        assert np.all(depth_map >= 0.0) and np.all(depth_map <= 100.0), (
            f"[DistanceEngine Boundary Error] Depth values out of expected metric range [0.0, 100.0] m: "
            f"min={np.min(depth_map):.2f}, max={np.max(depth_map):.2f}"
        )
        return True

    def raw_depth_to_meters(self, depth_val):
        """
        Returns metric depth in meters scaled by depth_scale.
        Enforces boundary contract: validates dtype and expected physical metric range [0.0, 100.0] m.
        Applies depth_scale exactly once here.
        """
        if depth_val is None:
            return None

        if isinstance(depth_val, np.ndarray):
            self.validate_depth_map(depth_val)
            return np.maximum(0.1, depth_val.astype(np.float32) * self.depth_scale)

        # Scalar validation
        assert isinstance(depth_val, (float, np.floating, int, np.integer)), (
            f"[DistanceEngine Boundary Error] Expected numeric depth, got {type(depth_val).__name__}"
        )
        assert not isinstance(depth_val, (np.uint8, np.int8)), (
            f"[DistanceEngine Boundary Error] Received uint8 depth value ({depth_val}). "
            "Metric model must provide float32 metric meters, not legacy 8-bit normalized depth."
        )

        val_float = float(depth_val)
        assert not (math.isnan(val_float) or math.isinf(val_float)), (
            "[DistanceEngine Boundary Error] Depth value is NaN or Inf."
        )
        assert 0.0 <= val_float <= 100.0, (
            f"[DistanceEngine Boundary Error] Expected metric distance in range [0.0, 100.0] meters, "
            f"got {val_float:.2f} m."
        )
        return max(0.1, val_float * self.depth_scale)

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
        Input distance_meters is already scaled by raw_depth_to_meters.
        """
        if distance_meters is None:
            return None
        return int(round(distance_meters / self.step_length))

    def calculate_safe_forward_steps(self, distance_meters):
        """
        Calculates how many steps the user can walk before hitting the safety margin.
        Input distance_meters is already scaled by raw_depth_to_meters.
        """
        if distance_meters is None:
            return 999 # effectively clear
            
        safe_dist = max(0.0, distance_meters - self.safety_margin)
        return self.meters_to_steps(safe_dist)
