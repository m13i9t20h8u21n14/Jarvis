import cv2
import os
import sys
import time
import glob
import numpy as np
from pathlib import Path
from collections import deque
from ultralytics import YOLO

# Link project root & Vision perception
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'Vision'))

from config_manager import get_dataset_root
from perception.depth import DepthEstimator
from perception.distance_engine import DistanceEngine
from perception.free_space_engine import FreeSpaceEngine
from floor_tracker import FloorTracker
from risk_scoring import RiskScoringEngine

def run_benchmark():
    print("=== Jarvis Full Pipeline FPS Benchmark ===")
    print("Loading models...")
    import torch

    cfg = DistanceEngine().history  # dummy check
    dist_engine = DistanceEngine()
    free_space_engine = FreeSpaceEngine(dist_engine)
    depth_estimator = DepthEstimator({})
    floor_tracker = FloorTracker()
    risk_engine = RiskScoringEngine()

    if torch.cuda.is_available():
        allocated_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved_mb = torch.cuda.memory_reserved() / (1024 ** 2)
        max_allocated_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[GPU MEMORY] With Dual Depth Models Loaded:")
        print(f"  Allocated:     {allocated_mb:.2f} MB")
        print(f"  Reserved:      {reserved_mb:.2f} MB")
        print(f"  Max Allocated: {max_allocated_mb:.2f} MB\n")

    yolo_model = YOLO(str(PROJECT_ROOT / 'yolov8n.pt'))
    nav_model = YOLO(str(PROJECT_ROOT / 'runs/detect/train-6/weights/best.pt'))
    class_names = {
        0: 'pothole', 1: 'door', 2: 'door', 3: 'door',
        4: 'sidewalk', 5: 'green light', 6: 'red light', 7: 'yellow light'
    }
    valid_nav_classes = ['car', 'person', 'bicycle', 'motorcycle', 'bus', 'truck', 'stop sign', 'traffic light', 'fire hydrant', 'bench', 'dog', 'cat']

    # Collect 220 real camera frames from dataset
    ds_images = Path(get_dataset_root()) / "dataset" / "train" / "images"
    image_paths = sorted(glob.glob(str(ds_images / "*.png")) + glob.glob(str(ds_images / "*.jpg")))
    if len(image_paths) < 220:
        # duplicate to reach at least 220
        image_paths = (image_paths * ((220 // len(image_paths)) + 1))[:220]
    else:
        image_paths = image_paths[:220]

    print(f"Loaded {len(image_paths)} real camera frames from dataset.")

    # State tracking variables exactly matching assistant.py
    object_history = {}
    highest_y_history = deque(maxlen=5)
    frame_count = 0
    last_frame_object_centers = {}
    wall_zero_steps_start_time = None
    last_spoken_obstacle = ""
    last_spoken_distance = 0
    last_spoken_is_urgent = False
    last_hazard_time = 0

    frame_times = []
    frame_times_with_indices = []
    
    print("\nStarting execution: 20 warm-up frames followed by 200 timed frames...")

    for i, path in enumerate(image_paths):
        frame = cv2.imread(path)
        if frame is None:
            continue
        # Standard camera resolution 640x480
        frame = cv2.resize(frame, (640, 480))
        height, width, _ = frame.shape
        screen_area = height * width

        is_timed = (i >= 20)
        if is_timed:
            t0 = time.perf_counter()

        # 1. Standard YOLO tracking
        results_standard = yolo_model.track(frame, persist=True, verbose=False)

        # 2. Custom Navigation YOLO pass
        results_nav = nav_model(frame, verbose=False) if nav_model else None

        # 3. Combine boxes from both models
        all_boxes = []
        for result in results_standard:
            for box in result.boxes:
                cls_name = yolo_model.names[int(box.cls[0].item())]
                if cls_name not in valid_nav_classes:
                    continue
                obj_id = int(box.id[0].item()) if box.id is not None else -1
                all_boxes.append((box, cls_name, obj_id))

        if results_nav:
            for result in results_nav:
                for box in result.boxes:
                    cls_id = int(box.cls[0].item())
                    obs_name = class_names.get(cls_id, "obstacle")
                    all_boxes.append((box, obs_name, -1))

        # 4. Metric Depth Inference
        raw_depth = depth_estimator.estimate(frame)

        # 5. Camera Motion Guard
        x_shifts = []
        all_object_centers = {}
        for box, obs_type, obj_id in all_boxes:
            if obj_id != -1:
                x1, _, x2, _ = box.xyxy[0]
                cx = (x1 + x2) / 2
                all_object_centers[obj_id] = cx
                if obj_id in last_frame_object_centers:
                    x_shifts.append(cx - last_frame_object_centers[obj_id])

        median_shift = np.median(x_shifts) if x_shifts else 0
        significant_camera_motion = abs(median_shift) > (width * 0.05)
        last_frame_object_centers = all_object_centers

        highest_risk_score = 0
        obstacle_detected = False
        obstacle_type = "obstacle"
        obstacle_location = "ahead"
        distance_steps = 0
        nav_command = "Stop"

        # 6. Object Risk & Depth Processing Loop
        for box, obs_type, obj_id in all_boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1_i, y1_i, x2_i, y2_i = int(x1), int(y1), int(x2), int(y2)
            center_x = (x1 + x2) / 2
            box_area = (x2 - x1) * (y2 - y1)
            ratio = float(box_area / screen_area)

            if obs_type in ('sidewalk', 'green light'):
                continue

            if center_x < width * 0.25 or center_x > width * 0.75:
                continue

            steps = 999
            if raw_depth is not None and ratio > 0:
                box_w = x2_i - x1_i
                box_h = y2_i - y1_i
                if obs_type == "pothole":
                    sample_y1 = max(y1_i, int(y2_i - box_h * 0.15))
                    sample_y2 = y2_i
                    sample_x1 = x1_i
                    sample_x2 = x2_i
                else:
                    sample_y1 = y1_i + int(box_h * 0.25)
                    sample_y2 = y1_i + int(box_h * 0.75)
                    sample_x1 = x1_i + int(box_w * 0.25)
                    sample_x2 = x1_i + int(box_w * 0.75)

                sample_y1 = max(0, min(sample_y1, raw_depth.shape[0]))
                sample_y2 = max(0, min(sample_y2, raw_depth.shape[0]))
                sample_x1 = max(0, min(sample_x1, raw_depth.shape[1]))
                sample_x2 = max(0, min(sample_x2, raw_depth.shape[1]))

                if sample_y2 > sample_y1 and sample_x2 > sample_x1:
                    box_depth_region = raw_depth[sample_y1:sample_y2, sample_x1:sample_x2]
                    if box_depth_region.size > 0:
                        depth_val = np.percentile(box_depth_region, 25)
                        dist_meters = dist_engine.raw_depth_to_meters(depth_val)
                        steps = dist_engine.meters_to_steps(dist_meters)
                    else:
                        steps = int(1.5 / np.sqrt(max(1e-6, ratio)))
                else:
                    steps = int(1.5 / np.sqrt(max(1e-6, ratio)))

            # Anti-false-positive stairs filter
            if obs_type == "stair" and raw_depth is not None:
                box_h = y2_i - y1_i
                margin = max(1, int(box_h * 0.1))
                if y1_i + margin < raw_depth.shape[0] and y2_i - margin >= 0:
                    top_region = raw_depth[y1_i:y1_i+margin, x1_i:x2_i]
                    bottom_region = raw_depth[y2_i-margin:y2_i, x1_i:x2_i]
                    if top_region.size > 0 and bottom_region.size > 0:
                        if np.median(top_region) - np.median(bottom_region) < 0.30:
                            continue

            if ratio > 0.002:
                warning_distance = 5
                if steps <= warning_distance:
                    if center_x < width * 0.33:
                        temp_location, temp_command = "left", "Move right"
                    elif center_x > width * 0.66:
                        temp_location, temp_command = "right", "Move left"
                    else:
                        temp_location, temp_command = "ahead", "Stop"

                    risk_score = risk_engine.calculate_risk(obs_type, steps, temp_location)
                    if risk_score > highest_risk_score or (risk_score == highest_risk_score and steps < distance_steps):
                        highest_risk_score, obstacle_detected, distance_steps = risk_score, True, steps
                        obstacle_type, obstacle_location, nav_command = obs_type, temp_location, temp_command

        # 7. Free Space Engine (Corridors & Wall Detection)
        if not obstacle_detected and raw_depth is not None and free_space_engine:
            corridors = free_space_engine.estimate(raw_depth)
            if corridors:
                wall = corridors.get("wall_geometry", {})
                if wall.get("detected", False):
                    wall_steps = free_space_engine.dist_engine.calculate_safe_forward_steps(wall.get("distance_meters", 999))
                    if 0 <= wall_steps <= 4:
                        obstacle_detected = True
                        obstacle_type = "Wall"
                        obstacle_location = "ahead"
                        distance_steps = wall_steps
                        nav_command = "Stop"

        # 8. Floor Tracker (Region Growing)
        safe_floor_mask, highest_y = floor_tracker.process_frame(frame)
        if safe_floor_mask is not None:
            highest_y_history.append(highest_y)
        else:
            highest_y_history.clear()

        # 9. Visualization & Display Pipeline
        annotated_frame = results_standard[0].plot()
        if safe_floor_mask is not None:
            green_overlay = np.zeros_like(annotated_frame)
            green_overlay[safe_floor_mask > 0] = (0, 255, 0)
            cv2.addWeighted(green_overlay, 0.3, annotated_frame, 1.0, 0, annotated_frame)

        cv2.line(annotated_frame, (int(width * 0.35), 0), (int(width * 0.35), height), (255, 0, 0), 2)
        cv2.line(annotated_frame, (int(width * 0.65), 0), (int(width * 0.65), height), (255, 0, 0), 2)

        if results_nav and len(results_nav) > 0 and len(results_nav[0].boxes) > 0:
            for box in results_nav[0].boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), (0, 165, 255), 2)

        cv2.imshow("Jarvis View", annotated_frame)
        cv2.waitKey(1)

        # Record elapsed time
        if is_timed:
            t1 = time.perf_counter()
            duration = t1 - t0
            frame_times.append(duration)
            frame_times_with_indices.append((len(frame_times) - 1, i, os.path.basename(path), duration))

        frame_count += 1

    cv2.destroyAllWindows()

    print("\n" + "="*50)
    print("BENCHMARK RESULTS (200 real camera frames):")
    avg_time = sum(frame_times) / len(frame_times)
    worst_time = max(frame_times)
    best_time = min(frame_times)
    avg_fps = 1.0 / avg_time
    worst_fps = 1.0 / worst_time
    best_fps = 1.0 / best_time

    print(f"Total Frames Timed: {len(frame_times)}")
    print(f"Average Loop Time:  {avg_time*1000:.1f} ms  -->  Average FPS: {avg_fps:.1f} FPS")
    print(f"Worst Frame Time:   {worst_time*1000:.1f} ms  -->  Worst FPS:   {worst_fps:.1f} FPS")
    print(f"Best Frame Time:    {best_time*1000:.1f} ms  -->  Best FPS:    {best_fps:.1f} FPS")
    print("="*50)

    # Print 5 slowest frames
    slowest_5 = sorted(frame_times_with_indices, key=lambda x: x[3], reverse=True)[:5]
    print("\n5 Slowest Frames Breakdown:")
    for rank, (timed_idx, abs_idx, fname, dur) in enumerate(slowest_5, 1):
        fps = 1.0 / dur
        print(f"  Rank {rank}: Timed Frame #{timed_idx:03d} (Total Frame #{abs_idx:03d}, {fname}) -> {dur*1000:.1f} ms ({fps:.1f} FPS)")
    print("="*50)

if __name__ == "__main__":
    run_benchmark()

