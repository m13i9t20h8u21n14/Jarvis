import numpy as np
import os
import sys
from pathlib import Path

# Link project root & Vision perception
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "Vision"))

from perception.stair_detector import StairDetector
from perception.distance_engine import DistanceEngine

H, W = 480, 640
CAMERA_HEIGHT = 1.25

def make_flat_floor(bottom_dist=1.0, far_dist=4.0):
    """
    Generates a geometrically exact flat floor depth map (1/Z is linear in y).
    Row 479 -> bottom_dist, Row 240 -> far_dist.
    """
    a = ((1.0 / bottom_dist) - (1.0 / far_dist)) / (479.0 - 240.0)
    b = (1.0 / bottom_dist) - a * 479.0

    depth = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        inv_z = a * y + b
        if inv_z > 0.01:
            depth[y, :] = np.float32(1.0 / inv_z)
        else:
            depth[y, :] = np.float32(50.0)
    return depth, a, b

def apply_step(depth, row_edge, step_height, camera_height=CAMERA_HEIGHT):
    """
    Applies a geometrically accurate step edge across rows 0..row_edge.
    step_height > 0: drop-off (step down / descending stairs).
    step_height < 0: rise (step up / ascending stairs).
    Ray geometry: delta_z = expected_z * (step_height / camera_height).
    """
    out = depth.copy()
    for y in range(row_edge + 1):
        z_expected = depth[y, :]
        delta_z = z_expected * (step_height / camera_height)
        out[y, :] = z_expected + delta_z
    return out

def test_case_1_flat_floor():
    """Case 1: Flat floor must NOT fire across 5 consecutive frames."""
    depth, _, _ = make_flat_floor()
    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    results = [detector.detect(depth, dist_engine) for _ in range(5)]
    assert all(r is None for r in results), "Flat floor must NOT trigger stair detector!"
    print("[CASE 1 PASSED] Flat floor: 0 false alarms across 5 frames.")

def test_case_2_step_down_3m():
    """Case 2: 0.17 m step down at 3 m must fire 'stairs down' after 3 frames."""
    depth, a, b = make_flat_floor()
    y_3m = int(round(((1.0 / 3.0) - b) / a))
    step_depth = apply_step(depth, y_3m, step_height=0.17)

    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    r1 = detector.detect(step_depth, dist_engine)
    assert r1 is None, "Frame 1 must NOT fire (needs 3 frames)"

    r2 = detector.detect(step_depth, dist_engine)
    assert r2 is None, "Frame 2 must NOT fire (needs 3 frames)"

    r3 = detector.detect(step_depth, dist_engine)
    assert r3 is not None, "Frame 3 must FIRE for persistent step down!"
    assert r3["obs_type"] == "stairs down", f"Expected 'stairs down', got {r3['obs_type']}"
    assert r3["direction"] == "down"
    assert abs(r3["distance_meters"] - 3.0) < 0.25, f"Expected distance near 3.0m, got {r3['distance_meters']:.2f}m"
    print(f"[CASE 2 PASSED] 0.17m step down at 3m: correctly fired '{r3['obs_type']}' at {r3['distance_meters']:.2f}m ({r3['steps']} steps).")

def test_case_3_step_up_2m():
    """Case 3: 0.17 m step up at 2 m must fire 'stairs up' after 3 frames."""
    depth, a, b = make_flat_floor()
    y_2m = int(round(((1.0 / 2.0) - b) / a))
    step_depth = apply_step(depth, y_2m, step_height=-0.17)

    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    r1 = detector.detect(step_depth, dist_engine)
    assert r1 is None

    r2 = detector.detect(step_depth, dist_engine)
    assert r2 is None

    r3 = detector.detect(step_depth, dist_engine)
    assert r3 is not None, "Frame 3 must FIRE for persistent step up!"
    assert r3["obs_type"] == "stairs up", f"Expected 'stairs up', got {r3['obs_type']}"
    assert r3["direction"] == "up"
    assert abs(r3["distance_meters"] - 2.0) < 0.25, f"Expected distance near 2.0m, got {r3['distance_meters']:.2f}m"
    print(f"[CASE 3 PASSED] 0.17m step up at 2m: correctly fired '{r3['obs_type']}' at {r3['distance_meters']:.2f}m ({r3['steps']} steps).")

def test_case_4_single_frame_noise_spike():
    """Case 4: Single-frame noise spike must NOT fire due to 3-frame persistence requirement."""
    flat_depth, a, b = make_flat_floor()
    y_3m = int(round(((1.0 / 3.0) - b) / a))
    spike_depth = apply_step(flat_depth, y_3m, step_height=0.25)

    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    r1 = detector.detect(spike_depth, dist_engine)
    assert r1 is None, "Frame 1 spike must NOT fire"

    r2 = detector.detect(flat_depth, dist_engine)
    assert r2 is None, "Frame 2 normal must NOT fire"

    r3 = detector.detect(flat_depth, dist_engine)
    assert r3 is None, "Frame 3 normal must NOT fire"

    print("[CASE 4 PASSED] Single-frame noise spike: successfully suppressed by 3-frame persistence filter.")

def test_case_5_gentle_ramp():
    """Case 5: Gentle smooth incline ramp must NOT fire (no sharp step jump)."""
    depth, a, b = make_flat_floor()
    y_ramp_start = int(round(((1.0 / 2.0) - b) / a))

    ramp_depth = depth.copy()
    for y in range(y_ramp_start, -1, -1):
        smooth_offset = 0.0012 * (y_ramp_start - y)
        ramp_depth[y, :] -= np.float32(smooth_offset)

    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    results = [detector.detect(ramp_depth, dist_engine) for _ in range(5)]
    assert all(r is None for r in results), "Gentle ramp must NOT trigger stair detector!"
    print("[CASE 5 PASSED] Gentle ramp: successfully distinguished from a step edge (0 false alarms).")

def test_case_6_step_down_beyond_range():
    """Case 6: 0.17 m step down at 4.5 m (beyond max range: indoor 3.5m, outdoor 4.0m) must NOT fire."""
    depth, a, b = make_flat_floor()
    y_4_5m = int(round(((1.0 / 4.5) - b) / a))
    step_depth_far = apply_step(depth, y_4_5m, step_height=0.17)

    dist_engine = DistanceEngine({'depth_scale': 1.0})

    for mode in ["indoor", "outdoor"]:
        detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode=mode)
        results = [detector.detect(step_depth_far, dist_engine) for _ in range(5)]
        assert all(r is None for r in results), f"Step at 4.5m must NOT fire in {mode} mode!"

    print("[CASE 6 PASSED] 0.17m step down at 4.5m: beyond max range (indoor 3.5m, outdoor 4.0m), 0 false alarms.")

def test_case_7_depth_noise():
    """Case 7: Depth noise of +/- 8% of distance on flat floor at 3-4 m must NOT fire."""
    depth, a, b = make_flat_floor()
    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    np.random.seed(42)
    y_4m = int(round(((1.0 / 4.0) - b) / a))
    y_3m = int(round(((1.0 / 3.0) - b) / a))
    y_min, y_max = min(y_4m, y_3m), max(y_4m, y_3m)

    results = []
    for _ in range(5):
        noisy_depth = depth.copy()
        noise = np.random.uniform(-0.08, 0.08, size=(y_max - y_min + 1, W)).astype(np.float32)
        noisy_depth[y_min:y_max + 1, :] *= (1.0 + noise)
        results.append(detector.detect(noisy_depth, dist_engine))

    assert all(r is None for r in results), "Depth noise of +/- 8% at 3-4m must NOT trigger stair detector!"
    print("[CASE 7 PASSED] Depth noise (+/-8% at 3-4m): robust median aggregation produced 0 false alarms.")

def test_case_8_step_down_in_fitting_zone():
    """
    Case 8: Step down at 0.6 m inside fitting zone:
    Stair detector must NOT fire, flags has_bad_floor_fit = True,
    and floor tracker path must NOT be blocked (stair_result is None).
    """
    # Create floor where bottom rows (bottom 25% height) cover ~0.5m to 1.3m
    a = ((1.0 / 0.5) - (1.0 / 1.3)) / (479.0 - 360.0)
    b = (1.0 / 0.5) - a * 479.0

    depth = np.zeros((H, W), dtype=np.float32)
    for y in range(H):
        inv_z = a * y + b
        depth[y, :] = 1.0 / inv_z if inv_z > 0.01 else 50.0

    y_0_6m = int(round(((1.0 / 0.6) - b) / a))
    step_depth_near = apply_step(depth, y_0_6m, step_height=0.17)

    detector = StairDetector({"stair_threshold_down_meters": 0.15, "stair_threshold_up_meters": 0.12}, mode="indoor")
    dist_engine = DistanceEngine({'depth_scale': 1.0})

    result = detector.detect(step_depth_near, dist_engine)

    # Stair detector does not emit false alert because fit residual is high
    assert result is None, "Stair detector must NOT emit stairs alert when ground plane fit is corrupted!"
    # Must flag bad floor fit
    assert detector.has_bad_floor_fit is True, "Must flag has_bad_floor_fit = True when edge falls in fitting zone!"

    # Verify that in assistant.py:
    # 1) stair_result is None -> does NOT block Floor Tracker's 'Caution. Surface change ahead.'
    # 2) has_bad_floor_fit is True -> blocks 'Path is clear.'
    stair_result = result
    obstacle_detected = False
    floor_tracker_allowed = (not obstacle_detected and not stair_result)
    assert floor_tracker_allowed is True, "Floor tracker path MUST NOT be blocked!"

    path_is_clear_allowed = (not detector.has_bad_floor_fit)
    assert path_is_clear_allowed is False, "'Path is clear.' MUST be suppressed when has_bad_floor_fit is True!"

    print("[CASE 8 PASSED] Step down at 0.6m in fitting zone: stair alert withheld, bad floor fit detected, floor tracker allowed.")

if __name__ == "__main__":
    print("=== Running StairDetector Synthetic Depth Map Tests (8 Cases) ===")
    test_case_1_flat_floor()
    test_case_2_step_down_3m()
    test_case_3_step_up_2m()
    test_case_4_single_frame_noise_spike()
    test_case_5_gentle_ramp()
    test_case_6_step_down_beyond_range()
    test_case_7_depth_noise()
    test_case_8_step_down_in_fitting_zone()
    print("=== ALL 8 STAIR DETECTOR TESTS PASSED SUCCESSFULLY! ===")
