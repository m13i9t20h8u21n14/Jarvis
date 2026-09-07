import numpy as np
import cv2
from collections import Counter

class FootpathGeometryEngine:
    def __init__(self, config=None):
        if config is None:
            config = {}
        
        # Region of Interest for footpath (lower center of the image)
        self.roi_x_start = config.get('roi_x_start', 0.20)
        self.roi_x_end = config.get('roi_x_end', 0.80)
        self.roi_y_start = config.get('roi_y_start', 0.55)
        self.roi_y_end = config.get('roi_y_end', 1.0)
        
        # Gradients threshold for Steps and Drops
        # These are metric differences (meters) between adjacent depth bands
        # (Since profile moves from bottom of screen to middle of screen)
        # A positive gradient means depth is increasing (further away).
        # A negative gradient means depth is decreasing (closer).
        self.step_up_threshold = config.get('step_up_threshold', -0.15) 
        self.step_down_threshold = config.get('step_down_threshold', 0.15)
        self.drop_off_threshold = config.get('drop_off_threshold', 0.40)
        
        # Temporal tracking
        self.history = {
            "LEFT": [],
            "CENTER": [],
            "RIGHT": []
        }
        self.history_max_len = config.get('history_frames', 5) # ~0.5s at 10fps
        
    def _extract_scan_lines(self, depth_map):
        """
        Extracts 3 vertical scan lines (LEFT, CENTER, RIGHT) from the ROI.
        Returns average depth profiles along the vertical axis for each region.
        """
        h, w = depth_map.shape
        
        x_start = int(w * self.roi_x_start)
        x_end = int(w * self.roi_x_end)
        y_start = int(h * self.roi_y_start)
        y_end = int(h * self.roi_y_end)
        
        roi = depth_map[y_start:y_end, x_start:x_end]
        
        if roi.size == 0:
            return {"LEFT": [], "CENTER": [], "RIGHT": []}
            
        segment_width = roi.shape[1] // 3
        
        left_roi = roi[:, :segment_width]
        center_roi = roi[:, segment_width:segment_width*2]
        right_roi = roi[:, segment_width*2:]
        
        # Collapse horizontally to get a 1D vertical profile (median depth at each Y row)
        # We reverse the array ([::-1]) so index 0 is the bottom of the screen (closest to user)
        # and index N is the top of the ROI (furthest away).
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            left_profile = np.nanmedian(left_roi, axis=1)[::-1]
            center_profile = np.nanmedian(center_roi, axis=1)[::-1]
            right_profile = np.nanmedian(right_roi, axis=1)[::-1]
        
        # Replace NaNs with 0
        left_profile = np.nan_to_num(left_profile, nan=0.0)
        center_profile = np.nan_to_num(center_profile, nan=0.0)
        right_profile = np.nan_to_num(right_profile, nan=0.0)
        
        return {
            "LEFT": left_profile,
            "CENTER": center_profile,
            "RIGHT": right_profile
        }
        
    def _analyze_profile(self, profile):
        """
        Analyzes a single 1D depth profile moving from near to far.
        Returns the primary geometric event detected.
        """
        if len(profile) < 5:
            return "FLAT_SURFACE", 999.0
            
        kernel_size = 5
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(profile, kernel, mode='valid')
        
        # Calculate gradients (difference between adjacent smoothed points)
        # Moving from index i to i+1 means looking further ahead physically.
        gradients = np.diff(smoothed)
        
        event = "FLAT_SURFACE"
        event_distance = 999.0
        
        for i, grad in enumerate(gradients):
            distance_at_event = smoothed[i]
            
            # Skip invalid or extremely close/far readings
            if distance_at_event <= 0.1 or distance_at_event > 10.0:
                continue
                
            if grad > self.drop_off_threshold:
                event = "DROP_OFF"
                event_distance = distance_at_event
                break # Prioritize biggest danger immediately
            elif grad > self.step_down_threshold and event == "FLAT_SURFACE":
                event = "STEP_DOWN"
                event_distance = distance_at_event
            elif grad < self.step_up_threshold and event == "FLAT_SURFACE":
                event = "STEP_UP"
                event_distance = distance_at_event
                
        return event, float(event_distance)

    def _temporal_filter(self, region, event, distance):
        self.history[region].append((event, distance))
        if len(self.history[region]) > self.history_max_len:
            self.history[region].pop(0)
            
        events = [e for e, d in self.history[region]]
        if len(events) == 0:
            return "FLAT_SURFACE", 999.0
            
        counts = Counter(events)
        most_common_event, count = counts.most_common(1)[0]
        
        # Must be present in at least 60% of recent frames to be confirmed
        threshold = max(1, int(self.history_max_len * 0.6))
        
        if count >= threshold and most_common_event != "FLAT_SURFACE":
            distances = [d for e, d in self.history[region] if e == most_common_event]
            avg_dist = float(sum(distances) / len(distances))
            return most_common_event, avg_dist
            
        return "FLAT_SURFACE", 999.0

    def process(self, depth_map):
        """
        Main entry point. Takes raw metric depth_map.
        Returns a dictionary mapping LEFT, CENTER, RIGHT to their geometric events.
        """
        if depth_map is None:
            return {}
            
        profiles = self._extract_scan_lines(depth_map)
        
        results = {}
        for region in ["LEFT", "CENTER", "RIGHT"]:
            prof = profiles[region]
            raw_event, raw_dist = self._analyze_profile(prof)
            stable_event, stable_dist = self._temporal_filter(region, raw_event, raw_dist)
            
            results[region] = {
                "event": stable_event,
                "distance": stable_dist,
                "profile": prof # keep for debug overlay
            }
            
        return results
