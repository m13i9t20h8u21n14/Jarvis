import os
import sys
import json
import pytest
from collections import deque
from pathlib import Path

# Ensure project root & Vision in path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / "Vision"))

from config_manager import (
    load_config,
    save_config,
    get_active_mode,
    get_active_profile,
    set_active_mode
)
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine
from perception.depth import DepthEstimator

def test_config_manager_profiles():
    cfg = load_config()
    assert "modes" in cfg
    assert "indoor" in cfg["modes"]
    assert "outdoor" in cfg["modes"]

    indoor = cfg["modes"]["indoor"]
    outdoor = cfg["modes"]["outdoor"]

    assert indoor["depth_checkpoint"] == "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    assert outdoor["depth_checkpoint"] == "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
    assert indoor["warning_distance_steps"] == 4
    assert outdoor["warning_distance_steps"] == 5
    assert indoor["clear_corridor_distance_meters"] == 3.0
    assert outdoor["clear_corridor_distance_meters"] == 5.0
    assert indoor["wall_distance_meters"] == 2.5
    assert outdoor["wall_distance_meters"] == 4.0

    # Indoor drops car, bus, truck, motorcycle; traffic light and stop sign are removed from both modes
    for dropped in ["car", "bus", "truck", "motorcycle"]:
        assert dropped not in indoor["valid_nav_classes"]
        assert dropped in outdoor["valid_nav_classes"]
    for removed in ["traffic light", "stop sign"]:
        assert removed not in indoor["valid_nav_classes"]
        assert removed not in outdoor["valid_nav_classes"]

def test_mode_switch_simulation():
    # Set distinct depth_scale values for indoor and outdoor to test dynamic scaling
    orig_cfg = load_config()
    test_cfg = load_config()
    test_cfg["modes"]["indoor"]["depth_scale"] = 0.85
    test_cfg["modes"]["outdoor"]["depth_scale"] = 1.25
    save_config(test_cfg)

    try:
        # Start with outdoor
        set_active_mode("outdoor")
        cfg = load_config()
        mode = get_active_mode(cfg)
        profile = get_active_profile(cfg, mode)

        depth_est = DepthEstimator(cfg, active_mode=mode)
        # Exactly one DistanceEngine instance, shared with FreeSpaceEngine
        dist_engine = DistanceEngine(cfg, mode=mode)
        free_space = FreeSpaceEngine(dist_engine, cfg, mode=mode)

        object_history = {1: {"areas": deque([100, 110]), "xs": deque([50, 52])}}
        highest_y_history = deque([100, 102, 105], maxlen=5)

        assert free_space.dist_engine is dist_engine
        assert depth_est.get_mode() == "outdoor"
        assert dist_engine.depth_scale == 1.25
        assert free_space.dist_engine.depth_scale == 1.25
        assert free_space.clear_corridor_dist == 5.0
        assert free_space.wall_dist_threshold == 4.0
        assert profile["warning_distance_steps"] == 5
        assert "car" in profile["valid_nav_classes"]

        # 1. Simulate "switch to indoor" / "in door mode"
        simulated_command = "switch to in door"
        import re
        norm_cmd = re.sub(r"\bin\s+door\b", "indoor", simulated_command.lower())
        match = re.search(r"\b(switch\s+to\s+indoor|indoor\s+mode)\b", norm_cmd)
        assert match is not None
        target_mode = "indoor"

        # Execute mode switch routine (identical to assistant.py)
        mode = target_mode
        set_active_mode(mode)
        cfg = load_config()
        profile = get_active_profile(cfg, mode)
        depth_est.set_mode(mode)
        dist_engine.update_profile(profile)
        free_space.update_profile(profile)

        # Assert shared instance and matching updated depth_scale
        assert free_space.dist_engine is dist_engine, "FreeSpaceEngine dist_engine must be the shared dist_engine instance!"
        assert free_space.dist_engine.depth_scale == 0.85, "FreeSpaceEngine dist_engine depth_scale must match indoor depth_scale!"
        assert dist_engine.depth_scale == 0.85, "DistanceEngine depth_scale must match indoor depth_scale!"

        object_history.clear()
        highest_y_history.clear()

        # Assert indoor states
        assert depth_est.get_mode() == "indoor"
        assert free_space.clear_corridor_dist == 3.0
        assert free_space.wall_dist_threshold == 2.5
        assert profile["warning_distance_steps"] == 4
        assert "car" not in profile["valid_nav_classes"]
        assert "person" in profile["valid_nav_classes"]
        assert len(object_history) == 0
        assert len(highest_y_history) == 0

        saved_cfg = load_config()
        assert saved_cfg["current_mode"] == "indoor"

        # Populate dummy histories again
        object_history[2] = {"areas": deque([200]), "xs": deque([80])}
        highest_y_history.append(250)
        assert len(object_history) == 1
        assert len(highest_y_history) == 1

        # 2. Simulate "switch to outdoor" / "outdoor mode"
        simulated_command = "switch to outdoor"
        norm_cmd = re.sub(r"\bout\s+door\b", "outdoor", simulated_command.lower())
        match = re.search(r"\b(switch\s+to\s+outdoor|outdoor\s+mode)\b", norm_cmd)
        assert match is not None
        target_mode = "outdoor"

        mode = target_mode
        set_active_mode(mode)
        cfg = load_config()
        profile = get_active_profile(cfg, mode)
        depth_est.set_mode(mode)
        dist_engine.update_profile(profile)
        free_space.update_profile(profile)

        # Assert shared instance and matching updated depth_scale
        assert free_space.dist_engine is dist_engine, "FreeSpaceEngine dist_engine must be the shared dist_engine instance!"
        assert free_space.dist_engine.depth_scale == 1.25, "FreeSpaceEngine dist_engine depth_scale must match outdoor depth_scale!"
        assert dist_engine.depth_scale == 1.25, "DistanceEngine depth_scale must match outdoor depth_scale!"

        object_history.clear()
        highest_y_history.clear()

        # Assert outdoor states
        assert depth_est.get_mode() == "outdoor"
        assert free_space.clear_corridor_dist == 5.0
        assert free_space.wall_dist_threshold == 4.0
        assert profile["warning_distance_steps"] == 5
        assert "car" in profile["valid_nav_classes"]
        assert len(object_history) == 0
        assert len(highest_y_history) == 0

        saved_cfg = load_config()
        assert saved_cfg["current_mode"] == "outdoor"
        print("\n[TEST PASSED] Mode switch simulation and shared DistanceEngine assertion verified successfully!")
    finally:
        save_config(orig_cfg)

if __name__ == "__main__":
    test_config_manager_profiles()
    test_mode_switch_simulation()
    print("All mode switch tests passed successfully!")
