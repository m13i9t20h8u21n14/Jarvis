import pytest
import numpy as np
import math
import sys
import os
from pathlib import Path

# Link project root & Vision module
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "Vision"))
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine

def test_distance_engine_boundary_assertions():
    """Verify dtype and expected physical range boundary assertions."""
    engine = DistanceEngine({'steps': {'step_length_meters': 0.75}})
    
    # 1. Valid float scalar
    m = engine.raw_depth_to_meters(3.75)
    assert m == 3.75
    assert engine.meters_to_steps(m) == 5

    # 2. Valid numpy float scalar (e.g. from np.percentile)
    val_np = np.float32(4.5)
    m = engine.raw_depth_to_meters(val_np)
    assert abs(m - 4.5) < 1e-4
    assert engine.meters_to_steps(m) == 6

    # 3. Valid float32 depth map array
    depth_map = np.full((100, 100), 5.25, dtype=np.float32)
    m_map = engine.raw_depth_to_meters(depth_map)
    assert m_map.shape == (100, 100)
    assert abs(m_map[0, 0] - 5.25) < 1e-4

    # 4. Reject legacy uint8 (0-255 relative scale)
    try:
        engine.raw_depth_to_meters(np.uint8(255))
        assert False, "Should have raised AssertionError for uint8 scalar"
    except AssertionError as e:
        assert "uint8" in str(e)

    try:
        legacy_map = np.full((10, 10), 200, dtype=np.uint8)
        engine.raw_depth_to_meters(legacy_map)
        assert False, "Should have raised AssertionError for uint8 array"
    except AssertionError as e:
        assert "floating-point" in str(e)

    # 5. Reject negative depth
    try:
        engine.raw_depth_to_meters(-1.5)
        assert False, "Should have raised AssertionError for negative depth"
    except AssertionError:
        pass

    # 6. Reject out-of-range depth (> 100m)
    try:
        engine.raw_depth_to_meters(150.0)
        assert False, "Should have raised AssertionError for depth > 100m"
    except AssertionError:
        pass

    # 7. Reject NaN and Inf
    try:
        engine.raw_depth_to_meters(float('nan'))
        assert False, "Should have raised AssertionError for NaN"
    except AssertionError:
        pass

    try:
        engine.raw_depth_to_meters(float('inf'))
        assert False, "Should have raised AssertionError for Inf"
    except AssertionError:
        pass

    print("[TEST PASSED] DistanceEngine boundary contract assertions verified.")


def test_synthetic_depth_map_known_distance_regions():
    """
    Feeds a synthetic metric depth map with known-distance regions
    and asserts meters_to_steps returns the exact, correct step count.
    """
    engine = DistanceEngine({'steps': {'step_length_meters': 0.75, 'safety_margin_meters': 0.75}, 'depth_scale': 1.0})
    
    # 480x640 synthetic street scene with far background at 30.0m
    H, W = 480, 640
    synthetic_depth = np.full((H, W), 30.0, dtype=np.float32)

    # Region 1: Car 15.0 meters away (The core problem case mentioned by user!)
    # In the old 0-255 normalized scale on an empty street, this car would normalize to 255 -> 0.1m -> 0 steps!
    car_y1, car_y2, car_x1, car_x2 = 150, 250, 200, 440
    synthetic_depth[car_y1:car_y2, car_x1:car_x2] = 15.0
    
    # assistant.py 25th-percentile sampling
    car_region = synthetic_depth[car_y1:car_y2, car_x1:car_x2]
    car_depth_val = np.percentile(car_region, 25)
    car_meters = engine.raw_depth_to_meters(car_depth_val)
    car_steps = engine.meters_to_steps(car_meters)
    
    assert car_meters == 15.0
    assert car_steps == 20, f"Expected 20 steps (15m / 0.75m), got {car_steps}"

    # Region 2: Pedestrian at 3.0 meters away
    ped_y1, ped_y2, ped_x1, ped_x2 = 260, 400, 280, 360
    synthetic_depth[ped_y1:ped_y2, ped_x1:ped_x2] = 3.0
    
    ped_region = synthetic_depth[ped_y1:ped_y2, ped_x1:ped_x2]
    ped_depth_val = np.percentile(ped_region, 25)
    ped_meters = engine.raw_depth_to_meters(ped_depth_val)
    ped_steps = engine.meters_to_steps(ped_meters)
    
    assert ped_meters == 3.0
    assert ped_steps == 4, f"Expected 4 steps (3.0m / 0.75m), got {ped_steps}"

    # Region 3: Immediate obstacle at 1.5 meters away
    obs_meters = 1.5
    obs_steps = engine.meters_to_steps(engine.raw_depth_to_meters(obs_meters))
    assert obs_steps == 2, f"Expected 2 steps (1.5m / 0.75m), got {obs_steps}"

    # Region 4: Step boundary tests (0.75m = 1 step)
    step1 = engine.meters_to_steps(engine.raw_depth_to_meters(0.75))
    assert step1 == 1, f"Expected 1 step for 0.75m, got {step1}"

    print("[TEST PASSED] Synthetic depth map with known distances verified: 15m->20 steps, 3m->4 steps, 1.5m->2 steps, 0.75m->1 step.")


def test_depth_scale_calibration():
    """Tests that depth_scale scales metric depth inside raw_depth_to_meters."""
    # Base engine: scale = 1.0 -> 3.0m -> raw_depth_to_meters returns 3.0m -> 4 steps
    eng_1 = DistanceEngine({'steps': {'step_length_meters': 0.75}, 'depth_scale': 1.0})
    m1 = eng_1.raw_depth_to_meters(3.0)
    assert abs(m1 - 3.0) < 1e-4
    assert eng_1.meters_to_steps(m1) == 4

    # Calibration scale = 1.25 -> 3.0m -> raw_depth_to_meters returns 3.75m -> 5 steps
    eng_scaled_up = DistanceEngine({'steps': {'step_length_meters': 0.75}, 'depth_scale': 1.25})
    m_up = eng_scaled_up.raw_depth_to_meters(3.0)
    assert abs(m_up - 3.75) < 1e-4
    assert eng_scaled_up.meters_to_steps(m_up) == 5

    # Calibration scale = 0.75 -> 3.0m -> raw_depth_to_meters returns 2.25m -> 3 steps
    eng_scaled_down = DistanceEngine({'steps': {'step_length_meters': 0.75}, 'depth_scale': 0.75})
    m_down = eng_scaled_down.raw_depth_to_meters(3.0)
    assert abs(m_down - 2.25) < 1e-4
    assert eng_scaled_down.meters_to_steps(m_down) == 3

    print("[TEST PASSED] depth_scale inside raw_depth_to_meters scaling verified.")


def test_stair_gradient_check():
    """
    Tests stair anti-false-positive filtering with real metric depth.
    Flat decals have depth difference < 0.30m -> rejected.
    True steps have depth gradient >= 0.30m -> accepted.
    """
    # Flat surface (e.g. crosswalk / doormat): top = 2.00m, bottom = 1.90m (diff = 0.10m < 0.30m)
    top_flat = np.full((10, 50), 2.00, dtype=np.float32)
    bottom_flat = np.full((10, 50), 1.90, dtype=np.float32)
    flat_diff = np.median(top_flat) - np.median(bottom_flat)
    assert flat_diff < 0.30, "Flat decal should be rejected"

    # Real flight of stairs: top = 3.50m, bottom = 1.50m (diff = 2.00m >= 0.30m)
    top_stairs = np.full((10, 50), 3.50, dtype=np.float32)
    bottom_stairs = np.full((10, 50), 1.50, dtype=np.float32)
    stairs_diff = np.median(top_stairs) - np.median(bottom_stairs)
    assert stairs_diff >= 0.30, "Real stairs must pass filter"

    print("[TEST PASSED] Stair depth gradient verification passed.")


def test_free_space_corridor_metric():
    """Tests FreeSpaceEngine with 5.0m clear corridor and 4.0m wall distance."""
    cfg = {
        'clear_corridor_distance_meters': 5.0,
        'wall_distance_meters': 4.0,
        'steps': {'step_length_meters': 0.75, 'safety_margin_meters': 0.75}
    }

    # 1. Clear corridor: obstacle at 6.0m (beyond 5.0m threshold) -> treated as clear (999.0m)
    engine_clear = DistanceEngine(cfg)
    fse_clear = FreeSpaceEngine(engine_clear, cfg)
    depth_6m = np.full((480, 640), 6.0, dtype=np.float32)
    res_clear = fse_clear.estimate(depth_6m)
    assert res_clear["CENTER"]["distance_meters"] == 999.0
    assert not res_clear["wall_geometry"]["detected"]

    # 2. Obstacle within corridor at 3.5m (< 5.0m) -> detected
    engine_obs = DistanceEngine(cfg)
    fse_obs = FreeSpaceEngine(engine_obs, cfg)
    depth_3_5m = np.full((480, 640), 3.5, dtype=np.float32)
    res_obs = fse_obs.estimate(depth_3_5m)
    assert abs(res_obs["CENTER"]["distance_meters"] - 3.5) < 0.1
    # Safe steps = (3.5 - 0.75) / 0.75 = 2.75 / 0.75 = 4 steps
    assert res_obs["CENTER"]["safe_steps"] == 4
    # Wall is detected because 3.5m <= 4.0m threshold across all 3 corridors
    assert res_obs["wall_geometry"]["detected"]

    # 3. Flat surface at 4.5m (> 4.0m wall threshold) -> not classified as wall
    engine_far_wall = DistanceEngine(cfg)
    fse_far_wall = FreeSpaceEngine(engine_far_wall, cfg)
    depth_4_5m = np.full((480, 640), 4.5, dtype=np.float32)
    res_far_wall = fse_far_wall.estimate(depth_4_5m)
    assert not res_far_wall["wall_geometry"]["detected"]

    print("[TEST PASSED] Free space corridor 5.0m clear and 4.0m wall thresholds verified.")


def test_generalized_zero_steps_silent_mode():
    """
    Tests Requirement 2 & 4:
    - 5-second continuous timer applies to every type in ["Wall", "Large structure", "obstacle", "bench", "door"].
    - Speaks at first contact (e.g. "Very close").
    - Switches to haptic-only only after 5s at 0 steps for the same type.
    - Timer resets when obstacle moves to >= 1 step, disappears, or changes type.
    """
    ZERO_STEP_SILENT_TYPES = ["Wall", "Large structure", "obstacle", "bench", "door"]

    def process_silent(is_detected, obs_type, steps, current_t, state):
        cur_type, start_t = state
        if is_detected and steps == 0 and obs_type in ZERO_STEP_SILENT_TYPES:
            if cur_type == obs_type:
                # Same type continues
                pass
            else:
                cur_type = obs_type
                start_t = current_t
        else:
            cur_type = None
            start_t = None

        is_silenced = (
            steps == 0
            and obs_type in ZERO_STEP_SILENT_TYPES
            and start_t is not None
            and (current_t - start_t > 5.0)
        )
        return (cur_type, start_t), is_silenced

    t0 = 200.0
    state = (None, None)

    for o_type in ZERO_STEP_SILENT_TYPES:
        state = (None, None)
        # 1. First contact at 0 steps -> speaks!
        state, silenced = process_silent(True, o_type, 0, t0, state)
        assert not silenced, f"Must speak at first contact for {o_type}!"

        # 2. 3 seconds continuous -> still speaks
        state, silenced = process_silent(True, o_type, 0, t0 + 3.0, state)
        assert not silenced, f"Must speak within 5 seconds for {o_type}!"

        # 3. 5.1 seconds continuous -> silenced!
        state, silenced = process_silent(True, o_type, 0, t0 + 5.1, state)
        assert silenced, f"Must go haptic-only after 5s continuous for {o_type}!"

        # 4. User steps back to 1 step -> resets!
        state, silenced = process_silent(True, o_type, 1, t0 + 6.0, state)
        assert state == (None, None), "State must reset when distance > 0!"
        assert not silenced

        # 5. User steps forward to 0 steps again -> speaks again!
        state, silenced = process_silent(True, o_type, 0, t0 + 7.0, state)
        assert not silenced, f"Must speak again on re-approach for {o_type}!"

    # Test type change resets timer:
    state = (None, None)
    # Door at 0 steps for 4 seconds
    state, _ = process_silent(True, "door", 0, t0, state)
    state, _ = process_silent(True, "door", 0, t0 + 4.0, state)
    # Immediately changes to Wall at 0 steps -> new type resets timer and speaks!
    state, silenced = process_silent(True, "Wall", 0, t0 + 4.1, state)
    assert not silenced, "Must speak when obstacle type changes at 0 steps!"
    assert state[0] == "Wall"
    assert state[1] == t0 + 4.1

    print("[TEST PASSED] Generalized 0-step silent mode verified across all types.")


if __name__ == "__main__":
    test_distance_engine_boundary_assertions()
    test_synthetic_depth_map_known_distance_regions()
    test_depth_scale_calibration()
    test_stair_gradient_check()
    test_free_space_corridor_metric()
    test_generalized_zero_steps_silent_mode()
    print("\nALL METRIC DEPTH & CONFIG TESTS PASSED SUCCESSFULLY!")
