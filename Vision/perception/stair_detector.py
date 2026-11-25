import numpy as np
import os
import sys

# Import shared config manager
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)
from config_manager import load_config, get_active_profile

class StairDetector:
    """
    Flat-floor metric depth step-edge detector.
    Analyzes the lower-central corridor (central 40% width, bottom 50% height),
    fits an expected ground plane profile from the safe bottom rows (in front of feet),
    and flags rows where actual depth departs from expected floor geometry:
      - Converts line-of-sight deviation delta_z into vertical step height h_step (meters perpendicular to floor).
      - Checks h_step against stair_threshold_down_meters / stair_threshold_up_meters.
      - Restricts search to rows with expected depth <= stair_max_range_meters.
      - Detects bad floor fit when an edge falls inside the bottom 25% fitting zone, flagging has_bad_floor_fit.
    Requires temporal persistence across 3 consecutive frames before emitting an obstacle.
    """
    def __init__(self, config=None, mode="outdoor"):
        self.config = config or {}
        self.mode = mode
        self.update_mode(self.mode, self.config)

        # Temporal tracking
        self.consecutive_frames = 0
        self.last_direction = None
        self.last_row = None
        self.last_depth = None
        self.has_bad_floor_fit = False

    def update_mode(self, mode, config=None):
        self.mode = mode
        if config is not None:
            self.config = config
        file_cfg = load_config()
        profile = get_active_profile(file_cfg, self.mode)

        # Profile thresholds (Indoor vs Outdoor)
        active_prof = get_active_profile(self.config, self.mode) if isinstance(self.config, dict) and "modes" in self.config else self.config
        self.threshold_down = float(active_prof.get(
            "stair_threshold_down_meters",
            profile.get("stair_threshold_down_meters", 0.15 if self.mode == "indoor" else 0.18)
        ))
        self.threshold_up = float(active_prof.get(
            "stair_threshold_up_meters",
            profile.get("stair_threshold_up_meters", 0.12 if self.mode == "indoor" else 0.15)
        ))
        self.max_range_meters = float(active_prof.get(
            "stair_max_range_meters",
            profile.get("stair_max_range_meters", 3.5 if self.mode == "indoor" else 4.0)
        ))
        self.camera_height = float(active_prof.get(
            "camera_height_meters",
            profile.get("camera_height_meters", 1.25)
        ))
        self.debug = bool(file_cfg.get("debug_stairs", False) or os.environ.get("DEBUG_STAIRS", "false").lower() in ("1", "true"))

    def reset_temporal(self):
        """Reset temporal persistence state."""
        self.consecutive_frames = 0
        self.last_direction = None
        self.last_row = None
        self.last_depth = None

    def reset(self):
        """Reset temporal state and fitting flags on mode switches or after hazard clearance."""
        self.reset_temporal()
        self.has_bad_floor_fit = False

    def detect(self, raw_depth, dist_engine=None):
        """
        Detects step edges in the input metric depth map.
        Returns a dict with detection details if persistent for >= 3 frames, else None.
        Sets self.has_bad_floor_fit = True if fitting zone (bottom 25%) is disrupted by an edge.
        """
        self.has_bad_floor_fit = False

        if raw_depth is None or not isinstance(raw_depth, np.ndarray):
            self.reset()
            return None

        h, w = raw_depth.shape[:2]
        if h < 20 or w < 20:
            self.reset()
            return None

        # 1. Lower-central band: central 40% width, bottom 50% height
        y_start = int(h * 0.50)
        y_end = h
        x_start = int(w * 0.30)
        x_end = int(w * 0.70)

        # Compute median metric depth for each row in the corridor
        row_medians = {}
        for y in range(y_start, y_end):
            row_data = raw_depth[y, x_start:x_end]
            valid = row_data[(row_data > 0.05) & (row_data < 40.0) & np.isfinite(row_data)]
            if len(valid) >= max(5, int((x_end - x_start) * 0.25)):
                row_medians[y] = float(np.median(valid))

        # 2. Fit flat-floor profile from the bottom rows (area in front of feet, bottom 25% height)
        y_fit_start = int(h * 0.75)
        fit_rows = [y for y in range(y_fit_start, y_end) if y in row_medians]
        if len(fit_rows) < 10:
            if self.debug:
                print("[DEBUG_STAIRS] row=None expected=N/A actual=N/A dir=none (insufficient ground rows)")
            self.reset()
            return None

        Y_fit = np.array(fit_rows, dtype=np.float64)
        Z_fit = np.array([row_medians[y] for y in fit_rows], dtype=np.float64)

        # In perspective projection of planar ground, inverse depth (1/Z) is strictly linear in y:
        # 1/Z = a * y + b.
        with np.errstate(divide='ignore', invalid='ignore'):
            inv_Z_fit = 1.0 / np.maximum(0.05, Z_fit)
            poly = np.polyfit(Y_fit, inv_Z_fit, 1)
            a, b = poly[0], poly[1]

        # Evaluate residual on the fitting zone to catch near-field edges (< ~1.3m)
        fit_pred_inv = a * Y_fit + b
        with np.errstate(divide='ignore', invalid='ignore'):
            fit_pred_z = np.where(fit_pred_inv > 1e-4, 1.0 / fit_pred_inv, 999.0)
        
        fit_residuals = np.abs(Z_fit - fit_pred_z)
        fit_rmse = float(np.sqrt(np.mean(fit_residuals ** 2)))
        fit_max_err = float(np.max(fit_residuals))

        # If an edge falls inside the bottom 25% fitting zone, the fit is bad (high residual)
        if a <= 1e-5 or fit_rmse > 0.07 or fit_max_err > 0.10:
            self.has_bad_floor_fit = True
            if self.debug:
                print(f"[DEBUG_STAIRS] row=None expected=N/A actual=N/A dir=none (bad floor fit: rmse={fit_rmse:.3f}m, max={fit_max_err:.3f}m)")
            self.reset_temporal()
            return None

        # Predict expected floor depth for all corridor rows
        expected_z = {}
        for y in range(y_start, y_end):
            pred_inv = a * y + b
            if pred_inv > 1e-4:
                expected_z[y] = 1.0 / pred_inv
            else:
                expected_z[y] = 999.0

        # 3. Scan from bottom up (closest to farthest), restricted to expected depth <= stair_max_range_meters
        curr_direction = None
        flagged_row = None
        flagged_depth = None
        flagged_expected = None
        flagged_step_height = None

        scan_rows = sorted([
            y for y in range(y_start, y_fit_start)
            if y in row_medians and expected_z[y] <= self.max_range_meters
        ], reverse=True)

        for y in scan_rows:
            actual = row_medians[y]
            expected = expected_z[y]
            delta_z = actual - expected

            # Incidence angle factor: sin(alpha) approx camera_height / expected (clamped to [0.1, 1.0])
            sin_alpha = min(1.0, max(0.1, self.camera_height / expected))

            prev_y = y + 1 if (y + 1) in row_medians else y + 2
            local_jump = (actual - row_medians[prev_y]) if prev_y in row_medians else 0.0

            # --- CASE A: Step Down (Drop-off / Descending Stairs) ---
            if delta_z > 0:
                h_down = delta_z * sin_alpha
                if h_down > self.threshold_down and (local_jump * sin_alpha >= 0.04 or h_down > self.threshold_down * 1.3):
                    curr_direction = "down"
                    flagged_row = y
                    flagged_expected = expected
                    flagged_depth = expected  # distance along the floor to the edge of the drop
                    flagged_step_height = h_down
                    break

            # --- CASE B: Step Up (Rising Step / Ascending Stairs) ---
            elif delta_z < 0:
                h_up = (-delta_z) * sin_alpha
                if h_up > self.threshold_up and ((-local_jump) * sin_alpha >= 0.035 or h_up > self.threshold_up * 1.3):
                    # Verify that depth stays closer for at least 3 consecutive rows (solid raised tread)
                    sustained_count = 0
                    for check_y in range(y, max(y_start, y - 4), -1):
                        if check_y in row_medians:
                            c_delta = expected_z[check_y] - row_medians[check_y]
                            c_sin = min(1.0, max(0.1, self.camera_height / expected_z[check_y]))
                            if c_delta * c_sin >= self.threshold_up * 0.75:
                                sustained_count += 1
                    if sustained_count >= 3:
                        curr_direction = "up"
                        flagged_row = y
                        flagged_expected = expected
                        flagged_depth = expected  # distance to the base of the rising step
                        flagged_step_height = h_up
                        break

        # 4. Debug output if enabled
        if self.debug:
            if curr_direction is not None:
                act = row_medians[flagged_row]
                print(f"[DEBUG_STAIRS] row={flagged_row} expected={flagged_expected:.2f}m actual={act:.2f}m dir={curr_direction} (height={flagged_step_height:.2f}m, consecutive={self.consecutive_frames + 1}/3)")
            else:
                print("[DEBUG_STAIRS] row=None expected=N/A actual=N/A dir=none")

        # 5. Temporal Persistence Filter (3 Consecutive Frames)
        if curr_direction is not None:
            if (self.last_direction == curr_direction and
                    self.last_row is not None and
                    abs(flagged_row - self.last_row) <= 15):
                self.consecutive_frames += 1
            else:
                self.consecutive_frames = 1

            self.last_direction = curr_direction
            self.last_row = flagged_row
            self.last_depth = flagged_depth
        else:
            self.reset()

        if self.consecutive_frames >= 3:
            final_depth = self.last_depth if self.last_depth is not None else 2.0
            if dist_engine is not None:
                scaled_meters = dist_engine.raw_depth_to_meters(final_depth)
                steps = dist_engine.meters_to_steps(scaled_meters)
            else:
                scaled_meters = max(0.1, final_depth)
                steps = max(0, int(round(scaled_meters / 0.75)))

            return {
                "detected": True,
                "obs_type": f"stairs {self.last_direction}",
                "direction": self.last_direction,
                "row": self.last_row,
                "distance_meters": scaled_meters,
                "steps": steps
            }

        return None
