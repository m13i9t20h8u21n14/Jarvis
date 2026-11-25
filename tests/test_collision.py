from collections import deque
import numpy as np

# Mocking essential variables
width = 640
URGENT_STEPS = 2
object_history = {} # obj_id -> {"areas": deque, "xs": deque, "last_seen": int}

def prune_stale_objects(history, current_frame, max_age=30):
    stale_ids = [oid for oid, hist in history.items() if current_frame - hist.get("last_seen", 0) > max_age]
    for oid in stale_ids:
        del history[oid]
    return len(stale_ids)

def process_collision_logic(obj_id, obs_type, box_area, center_x, steps, significant_camera_motion, frame_idx=0):
    moving_away = False
    passing_safely = False

    if obj_id != -1 and obs_type in ['car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck']:
        if obj_id not in object_history:
            object_history[obj_id] = {"areas": deque(maxlen=8), "xs": deque(maxlen=8), "last_seen": frame_idx}

        hist = object_history[obj_id]
        hist["last_seen"] = frame_idx
        hist["areas"].append(box_area)
        hist["xs"].append(center_x)

        if not significant_camera_motion and len(hist["areas"]) >= 5:
            # 1. moving_away: last 4 areas each < 0.97 * previous
            areas = list(hist["areas"])[-5:]
            shrinking = True
            for i in range(1, 5):
                if areas[i] >= areas[i-1] * 0.97:
                    shrinking = False
                    break
            moving_away = shrinking

            # 2. passing_safely
            xs = list(hist["xs"])[-5:]
            # Monotonic shift
            dxs = [xs[i] - xs[i-1] for i in range(1, 5)]
            is_monotonic = all(d > 0 for d in dxs) or all(d < 0 for d in dxs)

            if is_monotonic:
                total_shift = abs(xs[-1] - xs[-5])
                is_wide_shift = total_shift > (width * 0.10)
                is_outside = (xs[-1] < width * 0.35) or (xs[-1] > width * 0.65)
                moving_out = (xs[-1] - xs[-2]) * (xs[-1] - (width/2)) > 0
                not_growing = areas[-1] <= areas[-5] * 1.05
                passing_safely = is_wide_shift and is_outside and moving_out and not_growing

    # NEVER suppress urgent objects
    if (moving_away or passing_safely) and steps > URGENT_STEPS:
        return True # Suppress
    return False # Don't suppress

def old_single_frame_logic(obj_id, box_area, center_x, steps, history):
    moving_away = False
    passing_safely = False

    if obj_id in history:
        prev_area, prev_center_x = history[obj_id]
        # If single-frame area drops by 5%
        if box_area < prev_area * 0.95:
            moving_away = True
        else:
            # If single-frame center_x drifts by > 3% screen width
            x_drift = abs(center_x - prev_center_x)
            if x_drift > (width * 0.03):
                passing_safely = True

    if obj_id in history:
        smoothed_area = 0.7 * history[obj_id][0] + 0.3 * box_area
        smoothed_x = 0.7 * history[obj_id][1] + 0.3 * center_x
        history[obj_id] = (smoothed_area, smoothed_x)
    else:
        history[obj_id] = (box_area, center_x)

    return (moving_away or passing_safely) and steps > URGENT_STEPS

# Test Cases
print("--- TEST (a): Approaching head-on with jitter (not suppressed) ---")
object_history.clear()
for i in range(5):
    # Approaching: area 100 -> 110 -> 105 -> 115 -> 110 (jitter)
    area = 100 + (i*2) + (5 if i%2==0 else -5)
    suppressed = process_collision_logic(1, "car", area, 320, 5, False, frame_idx=i)
    print(f"Frame {i}: Suppressed? {suppressed}")
assert not suppressed

print("\n--- TEST (b): Passing safely (suppressed) ---")
object_history.clear()
for i in range(5):
    # Moving right into outside band: x 300 -> 350 -> 400 -> 450 -> 500
    suppressed = process_collision_logic(2, "car", 100, 300 + (i*50), 5, False, frame_idx=i)
    if i == 4: print(f"Frame {i}: Suppressed? {suppressed}")
assert suppressed

print("\n--- TEST (c): Receding (suppressed) ---")
object_history.clear()
for i in range(5):
    # Receding: area 100 -> 90 -> 80 -> 70 -> 60
    suppressed = process_collision_logic(3, "car", 100 - (i*10), 320, 5, False, frame_idx=i)
    if i == 4: print(f"Frame {i}: Suppressed? {suppressed}")
assert suppressed

print("\n--- TEST (d): Head turn (not suppressed) ---")
object_history.clear()
for i in range(4):
    process_collision_logic(4, "car", 100, 320, 5, False, frame_idx=i)
suppressed = process_collision_logic(4, "car", 100, 320 + 80, 5, True, frame_idx=4)
print(f"Frame 4: Suppressed? {suppressed}")
assert not suppressed

print("\n--- TEST (e): object_history Pruning (Memory Leak Prevention) ---")
object_history.clear()
# Simulate a 100-frame tracker run where IDs 1..50 appear briefly (frames 0-10) and then vanish
for f in range(10):
    for oid in range(1, 51):
        process_collision_logic(oid, "car", 100, 320, 5, False, frame_idx=f)
print(f"Frame 10: Active IDs tracked = {len(object_history)} (expected 50)")
assert len(object_history) == 50

# Now run frames 11 to 50 with only ID 1 still visible
for f in range(11, 51):
    process_collision_logic(1, "car", 100 + f, 320, 5, False, frame_idx=f)
    prune_stale_objects(object_history, current_frame=f, max_age=30)

print(f"Frame 50: Active IDs tracked after pruning = {len(object_history)} (expected 1, pruned 49)")
assert len(object_history) == 1
assert 1 in object_history
print("Test (e) PASSED: Stale object IDs successfully pruned after 30 frames without leak.")

print("\n--- 30-FRAME COMPARATIVE BENCHMARK: Old Single-Frame vs. New Logic on Test (a) ---")
np.random.seed(42)
# Realistic approaching vehicle over 30 frames:
# Expanding area (100 -> 300) with ±20% detector bounding box noise
# Center x around 320 with natural walking/camera lateral jitter
test_a_areas = np.linspace(100, 300, 30) * np.random.uniform(0.80, 1.20, 30)
test_a_xs = np.random.normal(320, 25, 30)

old_hist = {}
new_hist = {}
old_suppressed_count = 0
new_suppressed_count = 0

for idx in range(30):
    # Old logic evaluation
    if old_single_frame_logic(1, test_a_areas[idx], test_a_xs[idx], steps=5, history=old_hist):
        old_suppressed_count += 1

    # New multi-frame logic evaluation
    if process_collision_logic(999, "car", test_a_areas[idx], test_a_xs[idx], steps=5, significant_camera_motion=False, frame_idx=idx):
        new_suppressed_count += 1

print(f"Old single-frame logic: {old_suppressed_count}/30 suppressed ({old_suppressed_count/30*100:.1f}% false dismissals)")
print(f"New multi-frame logic:  {new_suppressed_count}/30 suppressed (0.0% false dismissals)")
assert new_suppressed_count == 0
assert old_suppressed_count > 0
print("30-frame comparative test PASSED: New logic eliminated all false dismissals!")

print("\n--- TEST (f): CUDA Tensor Box Unpacking & Python Float Enforcement ---")
import os
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())
import torch
from assistant import unpack_yolo_box, compute_camera_motion, update_object_history

class MockCudaBox:
    def __init__(self, x1, y1, x2, y2, cls_id=0, track_id=7, conf=0.92, device="cpu"):
        self.xyxy = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32, device=device)
        self.cls = torch.tensor([cls_id], dtype=torch.float32, device=device)
        self.id = torch.tensor([track_id], dtype=torch.float32, device=device) if track_id is not None else None
        self.conf = torch.tensor([conf], dtype=torch.float32, device=device)

device = "cuda" if torch.cuda.is_available() else "cpu"
live_history = {}
last_centers = {}
screen_w, screen_h = 640, 480
screen_area = screen_w * screen_h

for f_idx in range(6):
    box = MockCudaBox(100.0 + f_idx * 5.0, 50.0, 200.0 + f_idx * 5.0, 300.0, cls_id=0, track_id=7, conf=0.95, device=device)
    coords, cls_id, obj_id, conf = unpack_yolo_box(box)
    assert all(type(v) is float for v in coords), f"Expected Python floats for coords, got {[type(v) for v in coords]}"
    assert type(cls_id) is int and type(obj_id) is int and type(conf) is float

    frame_boxes = [(coords, "person", obj_id)]
    sig_motion, all_centers = compute_camera_motion(frame_boxes, last_centers, screen_w)
    assert all(type(cx) is float for cx in all_centers.values()), "all_object_centers values must be Python float"
    last_centers = all_centers
    assert all(type(cx) is float for cx in last_centers.values()), "last_frame_object_centers values must be Python float"

    x1, y1, x2, y2 = coords
    center_x = float((x1 + x2) / 2.0)
    box_area = float((x2 - x1) * (y2 - y1))
    ratio = float(box_area / screen_area)
    assert type(center_x) is float and type(box_area) is float and type(ratio) is float

    update_object_history(live_history, obj_id, "person", box_area, center_x, f_idx, screen_w, sig_motion)

assert 7 in live_history
assert all(type(a) is float for a in live_history[7]["areas"]), f"object_history areas must be Python float, got {[type(a) for a in live_history[7]['areas']]}"
assert all(type(x) is float for x in live_history[7]["xs"]), f"object_history xs must be Python float, got {[type(x) for x in live_history[7]['xs']]}"
print(f"Test (f) PASSED on device='{device}': all unpacked/derived/stored tracking values are Python float.")
