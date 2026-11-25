import numpy as np
from collections import deque

width = 640
URGENT_STEPS = 2

def old_logic(obj_id, box_area, center_x, steps, history):
    moving_away = False
    passing_safely = False

    if obj_id in history:
        prev_area, prev_center_x = history[obj_id]
        if box_area < prev_area * 0.95:
            moving_away = True
        else:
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

def new_logic(obj_id, box_area, center_x, steps, history, significant_camera_motion=False):
    moving_away = False
    passing_safely = False

    if obj_id not in history:
        history[obj_id] = {"areas": deque(maxlen=8), "xs": deque(maxlen=8)}

    hist = history[obj_id]
    hist["areas"].append(box_area)
    hist["xs"].append(center_x)

    if not significant_camera_motion and len(hist["areas"]) >= 5:
        areas = list(hist["areas"])[-5:]
        shrinking = True
        for i in range(1, 5):
            if areas[i] >= areas[i-1] * 0.97:
                shrinking = False
                break
        moving_away = shrinking

        xs = list(hist["xs"])[-5:]
        dxs = [xs[i] - xs[i-1] for i in range(1, 5)]
        is_monotonic = all(d > 0 for d in dxs) or all(d < 0 for d in dxs)

        if is_monotonic:
            total_shift = abs(xs[-1] - xs[-5])
            is_wide_shift = total_shift > (width * 0.10)
            is_outside = (xs[-1] < width * 0.35) or (xs[-1] > width * 0.65)
            moving_out = (xs[-1] - xs[-2]) * (xs[-1] - (width/2)) > 0
            not_growing = areas[-1] <= areas[-5] * 1.05
            passing_safely = is_wide_shift and is_outside and moving_out and not_growing

    return (moving_away or passing_safely) and steps > URGENT_STEPS

np.random.seed(42)
sequence_areas = np.linspace(100, 300, 30) * np.random.uniform(0.80, 1.20, 30)
sequence_xs = np.random.normal(320, 25, 30) # More horizontal jitter

old_history = {}
new_history = {}
old_suppressions = 0
new_suppressions = 0

for i in range(30):
    if old_logic(1, sequence_areas[i], sequence_xs[i], 5, old_history):
        old_suppressions += 1
    if new_logic(1, sequence_areas[i], sequence_xs[i], 5, new_history):
        new_suppressions += 1

print(f"Test (a-noisier) 30-frame sequence with ±20% jitter and horizontal drift:")
print(f"Old logic suppressed: {old_suppressions}/30 frames")
print(f"New logic suppressed: {new_suppressions}/30 frames")
