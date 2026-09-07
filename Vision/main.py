import time
import cv2
import yaml
import argparse
import threading
import copy
import numpy as np

from camera.camera import CameraThread
from perception.image_quality import ImageQualityChecker
from perception.enhancement import LowLightEnhancer
from perception.depth import DepthEstimator
from perception.depth_processing import DepthProcessor
from perception.free_space_engine import FreeSpaceEngine
from perception.distance_engine import DistanceEngine
from perception.motion import MotionDetector
from navigation.navigation_engine import NavigationEngine
from navigation.footpath_geometry import FootpathGeometryEngine
from speech.speech_engine import SpeechEngine
from utils.performance import PerformanceTracker
from utils.visualization import Visualizer

from perception.surface_detector import SurfaceDetector
from perception.surface_fusion import SurfaceFusionEngine
from perception.stair_detector import StairDetector

from scene.scene_state import SceneState, TrackedObject
from perception.object_detector import ObjectDetector
from utils.profiler import Profiler
import torch

def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

class ObjectDetectionWorker:
    def __init__(self, camera, inference_worker, config_pack, profiler, distance_engine):
        self.camera = camera
        self.inference_worker = inference_worker
        self.profiler = profiler
        self.distance_engine = distance_engine
        self.detector = ObjectDetector(config_pack)
        self.scene_state = SceneState()
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
    def get_scene_state(self):
        return self.scene_state.get_objects()

    def _loop(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            inf_state = self.inference_worker.get_latest_state()
            depth_map = inf_state.get("depth_smoothed", None)
            
            self.profiler.tick("YOLO")
            self.profiler.start_timer("YOLO")
            results = self.detector.detect_and_track(frame)
            self.profiler.stop_timer("YOLO")
            
            new_objects = []
            if len(results) > 0 and results[0].boxes is not None:
                boxes = results[0].boxes
                names = results[0].names
                
                for box in boxes:
                    conf = float(box.conf[0])
                    if conf < 0.25:
                        continue
                        
                    label = names[int(box.cls[0])]
                    if box.id is None:
                        continue
                    track_id = int(box.id[0])
                    
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    
                    center_x = (x1 + x2) / 2
                    width = frame.shape[1]
                    if center_x < width * 0.33:
                        position = "slightly left"
                    elif center_x > width * 0.66:
                        position = "slightly right"
                    else:
                        position = "ahead"
                        
                    distance = None
                    if depth_map is not None:
                        region = depth_map[y1:y2, x1:x2]
                        if region.size > 0:
                            distance_val = float(np.median(region))
                            # Use distance engine for consistent metric approximation
                            raw_dist = self.distance_engine.raw_depth_to_meters(distance_val)
                            distance = self.distance_engine.smooth_distance(f"obj_{track_id}", raw_dist)
                            
                    obj = TrackedObject(
                        track_id=track_id,
                        label=label,
                        confidence=conf,
                        bbox=[x1, y1, x2, y2],
                        position=position,
                        distance=distance
                    )
                    new_objects.append(obj)
            
            self.scene_state.update_objects(new_objects)
            time.sleep(0.05) # ~20 FPS limit for detection thread

class ArchitecturalWorker:
    def __init__(self, camera, inference_worker, config_pack, profiler):
        self.camera = camera
        self.inference_worker = inference_worker
        self.profiler = profiler
        
        from perception.architectural_detector import ArchitecturalDetector
        self.detector = ArchitecturalDetector(config_pack['models']['depth_model'])
        
        self.latest_objects = []
        self.latest_overlay = []
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
    def get_latest_results(self):
        with self.lock:
            return copy.copy(self.latest_objects), copy.copy(self.latest_overlay)

    def _loop(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            inf_state = self.inference_worker.get_latest_state()
            depth_map = inf_state.get("depth_smoothed", None)
            
            if depth_map is None:
                time.sleep(0.01)
                continue
            
            self.profiler.tick("Arch")
            self.profiler.start_timer("Arch")
            objects, overlay = self.detector.estimate(frame, depth_map)
            self.profiler.stop_timer("Arch")
            
            track_objs = []
            for i, obj_dict in enumerate(objects):
                t_obj = TrackedObject(
                    track_id=10000 + i,
                    label=obj_dict["label"],
                    confidence=obj_dict["confidence"],
                    bbox=obj_dict["bbox"],
                    position=obj_dict["position"],
                    distance=obj_dict["distance_m"]
                )
                track_objs.append(t_obj)
            
            with self.lock:
                self.latest_objects = track_objs
                self.latest_overlay = overlay
                
            # Adaptive 10 FPS max
            time.sleep(0.1)

class SurfaceWorker:
    def __init__(self, camera, inference_worker, config_pack, profiler):
        self.camera = camera
        self.inference_worker = inference_worker
        self.profiler = profiler
        
        self.detector = SurfaceDetector(config_pack.get('models', {}))
        self.fusion_engine = SurfaceFusionEngine(config_pack)
        
        self.latest_surfaces = []
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
    def get_latest_surfaces(self):
        with self.lock:
            return copy.copy(self.latest_surfaces)

    def _loop(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            inf_state = self.inference_worker.get_latest_state()
            depth_map = inf_state.get("depth_smoothed", None)
            
            if depth_map is None:
                time.sleep(0.01)
                continue
            
            self.profiler.tick("Surface")
            self.profiler.start_timer("Surface")
            
            raw_surfaces = self.detector.estimate(frame)
            fused = self.fusion_engine.process(raw_surfaces, depth_map)
            
            self.profiler.stop_timer("Surface")
            
            with self.lock:
                self.latest_surfaces = fused
                
            time.sleep(0.1) # 10 FPS max

class StairWorker:
    """Dedicated stair detection thread using the StairVision YOLOv8n model."""
    def __init__(self, camera, inference_worker, config_pack, profiler):
        self.camera = camera
        self.inference_worker = inference_worker
        self.profiler = profiler
        
        stair_config = config_pack['navigation'].get('stair_detector', {})
        stair_config['device'] = config_pack['models']['depth_model'].get('device', 'cuda')
        stair_config['step_length_m'] = config_pack['navigation'].get('step_length_m', 0.75)
        self.detector = StairDetector(stair_config)
        
        self.latest_stairs = []
        self.running = False
        self.thread = None
        self.lock = threading.Lock()

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
    def get_latest_stairs(self):
        with self.lock:
            return copy.copy(self.latest_stairs)

    def _loop(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            inf_state = self.inference_worker.get_latest_state()
            depth_map = inf_state.get("depth_smoothed", None)
            
            self.profiler.tick("Stair")
            self.profiler.start_timer("Stair")
            
            confirmed = self.detector.detect_with_temporal(frame, depth_map)
            
            self.profiler.stop_timer("Stair")
            
            with self.lock:
                self.latest_stairs = confirmed
                
            time.sleep(0.05) # 20 FPS max

class InferenceWorker:
    def __init__(self, camera, speech, config_pack, profiler, distance_engine):
        self.camera = camera
        self.speech = speech
        self.profiler = profiler
        self.quality_checker = ImageQualityChecker()
        self.enhancer = LowLightEnhancer()
        self.depth_estimator = DepthEstimator(config_pack['models']['depth_model'])
        self.depth_processor = DepthProcessor(config_pack['camera'])
        self.free_space_engine = FreeSpaceEngine(distance_engine)
        self.footpath_geometry = FootpathGeometryEngine(config_pack['navigation'].get('footpath_geometry', {}))
        self.motion_det = MotionDetector()
        self.nav_engine = NavigationEngine(config_pack['navigation'])
        
        from intelligence.risk_engine import RiskEngine
        self.risk_engine = RiskEngine(speech, config_pack['navigation'])
        self.object_worker = None
        self.arch_worker = None
        self.surface_worker = None
        self.stair_worker = None
        
        self.running = False
        self.thread = None
        self.state_lock = threading.Lock()
        
        self.temporal_cfg = config_pack['navigation'].get('temporal', {
            'track_memory_seconds': 0.75,
            'unclear_confirmation_seconds': 2.0,
            'unclear_warning_cooldown_seconds': 5.0
        })
        
        self.last_stable_time = 0.0
        self.last_stable_state = {
            "depth_smoothed": None,
            "corridors": None,
            "footpath_events": None,
            "nav_result": {"stop_required": False, "recommended_direction": "NONE", "max_safe_steps": 0},
            "approaching": False,
            "usable": True
        }
        self.last_stable_objects = []
        
        self.unclear_start_time = 0.0
        self.last_unclear_warning_time = 0.0
        
        self.latest_result = {
            "depth_smoothed": None,
            "corridors": None,
            "footpath_events": None,
            "fused_surfaces": [],
            "stair_detections": [],
            "nav_result": {"stop_required": False, "recommended_direction": "NONE", "max_safe_steps": 0},
            "approaching": False,
            "usable": True
        }

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)

    def get_latest_state(self):
        with self.state_lock:
            return copy.copy(self.latest_result)

    def _loop(self):
        while self.running:
            frame = self.camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            self.profiler.tick("Total")
            self.profiler.start_timer("Total")
            
            q_result = self.quality_checker.check(frame)
            usable = q_result['usable']
            current_time = time.time()
            
            if not usable:
                if self.unclear_start_time == 0.0:
                    self.unclear_start_time = current_time
                    
                time_unclear = current_time - self.unclear_start_time
                
                # Temporal Memory Fallback
                if current_time - self.last_stable_time < self.temporal_cfg['track_memory_seconds']:
                    depth_smoothed = self.last_stable_state["depth_smoothed"]
                    corridors = self.last_stable_state["corridors"]
                    nav_result = self.last_stable_state["nav_result"]
                    approaching = self.last_stable_state["approaching"]
                    scene_objects = self.last_stable_objects
                else:
                    depth_smoothed = None
                    corridors = None
                    footpath_events = None
                    approaching = False
                    nav_result = {"stop_required": False, "recommended_direction": "NONE", "max_safe_steps": 0}
                    scene_objects = []
                    
                    if time_unclear > self.temporal_cfg['unclear_confirmation_seconds']:
                        if current_time - self.last_unclear_warning_time > self.temporal_cfg['unclear_warning_cooldown_seconds']:
                            self.speech.speak("Vision is unclear.", is_emergency=True)
                            self.last_unclear_warning_time = current_time
            else:
                self.unclear_start_time = 0.0
                
                enhanced_frame = self.enhancer.enhance(frame, q_result['low_light_score'])
                
                self.profiler.tick("Depth")
                self.profiler.start_timer("Depth")
                raw_depth = self.depth_estimator.estimate(enhanced_frame)
                self.profiler.stop_timer("Depth")
                
                depth_smoothed = self.depth_processor.process(raw_depth)
                corridors = self.free_space_engine.estimate(depth_smoothed)
                
                self.profiler.tick("Geom")
                self.profiler.start_timer("Geom")
                footpath_events = self.footpath_geometry.process(depth_smoothed)
                self.profiler.stop_timer("Geom")
                
                approaching = self.motion_det.detect(depth_smoothed)
                
                scene_objects = self.object_worker.get_scene_state() if getattr(self, 'object_worker', None) is not None else []
                
                arch_objects = []
                if getattr(self, 'arch_worker', None) is not None:
                    arch_objects, _ = self.arch_worker.get_latest_results()
                scene_objects.extend(arch_objects)
                
                fused_surfaces = []
                if getattr(self, 'surface_worker', None) is not None:
                    fused_surfaces = self.surface_worker.get_latest_surfaces()
                
                stair_detections = []
                if getattr(self, 'stair_worker', None) is not None:
                    stair_detections = self.stair_worker.get_latest_stairs()
                
                # Geometric Wall Injection
                has_wall = any(obj.label == "wall" for obj in scene_objects)
                if corridors and corridors.get("wall_geometry", {}).get("detected", False) and not has_wall:
                    wall_obj = TrackedObject(
                        track_id=9999,
                        label="wall",
                        confidence=1.0,
                        bbox=[0, 0, frame.shape[1], frame.shape[0]],
                        position="ahead",
                        distance=corridors["wall_geometry"]["distance_meters"]
                    )
                    scene_objects.append(wall_obj)
                
                nav_result = self.nav_engine.process(corridors)
                self.risk_engine.process(nav_result, scene_objects, corridors, footpath_events, fused_surfaces, stair_detections)
                
                # Update stable memory
                self.last_stable_time = current_time
                self.last_stable_state = {
                    "depth_smoothed": depth_smoothed,
                    "corridors": corridors,
                    "footpath_events": footpath_events,
                    "nav_result": nav_result,
                    "approaching": approaching,
                    "usable": True
                }
                self.last_stable_objects = scene_objects

            self.profiler.stop_timer("Total")

            with self.state_lock:
                self.latest_result["depth_smoothed"] = depth_smoothed
                self.latest_result["corridors"] = corridors
                self.latest_result["footpath_events"] = footpath_events
                self.latest_result["fused_surfaces"] = fused_surfaces
                self.latest_result["stair_detections"] = stair_detections
                self.latest_result["nav_result"] = nav_result
                self.latest_result["approaching"] = approaching
                self.latest_result["usable"] = usable
                
            time.sleep(0.005)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', type=str, help='Path to test video file')
    args = parser.parse_args()

    config_pack = {
        'camera': load_config('config/camera.yaml'),
        'navigation': load_config('config/navigation.yaml'),
        'models': load_config('config/models.yaml')
    }
    
    if args.video:
        print(f"[VISION] Running in Video Test Mode: {args.video}")
        config_pack['camera']['camera']['index'] = args.video
        
    print("============================================================")
    print("                 PHASE 1 STARTUP CHECK                      ")
    print("============================================================")
    
    if not torch.cuda.is_available():
        print("[CRITICAL ERROR] CUDA is NOT available. Falling back to CPU is unacceptable for Phase 1.")
        print("[DIAGNOSTICS] PyTorch version:", torch.__version__)
        print("[DIAGNOSTICS] CUDA version:", torch.version.cuda)
        print("System explicitly halting to enforce hardware requirements.")
        exit(1)
        
    print(f"[OK] CUDA available: True")
    print(f"[OK] GPU Name: {torch.cuda.get_device_name(0)}")
    print(f"[OK] CUDA version: {torch.version.cuda}")
    print(f"[OK] PyTorch version: {torch.__version__}")
    
    mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[OK] GPU Memory: {mem_total:.2f} GB")
    print("============================================================")
        
    profiler = Profiler()
    distance_engine = DistanceEngine(config_pack['navigation'])
    
    camera = CameraThread(config_pack['camera']['camera'])
    camera.start()
    
    speech = SpeechEngine(config_pack['navigation']['speech'])
    speech.start()
    
    inference_worker = InferenceWorker(camera, speech, config_pack, profiler, distance_engine)
    inference_worker.start()
    
    object_worker = ObjectDetectionWorker(camera, inference_worker, config_pack, profiler, distance_engine)
    object_worker.start()
    
    inference_worker.object_worker = object_worker
    
    arch_worker = ArchitecturalWorker(camera, inference_worker, config_pack, profiler)
    arch_worker.start()
    inference_worker.arch_worker = arch_worker
    
    surface_worker = SurfaceWorker(camera, inference_worker, config_pack, profiler)
    surface_worker.start()
    inference_worker.surface_worker = surface_worker
    
    stair_worker = StairWorker(camera, inference_worker, config_pack, profiler)
    stair_worker.start()
    inference_worker.stair_worker = stair_worker
    
    vis = Visualizer()
    vis.enabled = True
    
    print("[VISION] System initialized in PHASE 1 RESET. Press 'd' to toggle debug, 'q' to quit.")
    speech.speak("Vision ready.", is_emergency=False)
    
    try:
        while True:
            frame = camera.get_latest_frame()
            if frame is None:
                time.sleep(0.01)
                continue
                
            state = inference_worker.get_latest_state()
            scene_objects = object_worker.get_scene_state()
            
            # Using basic debug display for now
            display = frame.copy()
            if state["depth_smoothed"] is not None and vis.enabled:
                depth_color = cv2.applyColorMap(state["depth_smoothed"], cv2.COLORMAP_JET)
                display = cv2.addWeighted(display, 0.6, depth_color, 0.4, 0)
                
            if vis.enabled:
                # Corridors debug text
                if state["corridors"]:
                    c = state["corridors"]
                    l_s, c_s, r_s = c['LEFT']['safe_steps'], c['CENTER']['safe_steps'], c['RIGHT']['safe_steps']
                    cv2.putText(display, f"L:{l_s} C:{c_s} R:{r_s} steps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    
                nearest_obj_dist = 999.0
                for obj in scene_objects:
                    x1, y1, x2, y2 = obj.bbox
                    cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    obj_steps = distance_engine.meters_to_steps(obj.distance) if obj.distance else 0
                    dist_str = f"{obj.distance:.1f}m ({obj_steps}s)" if obj.distance else "N/A"
                    label = f"[{obj.track_id}] {obj.label} {int(obj.confidence*100)}% {dist_str}"
                    cv2.putText(display, label, (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    if obj.distance and obj.distance < nearest_obj_dist:
                        nearest_obj_dist = obj.distance
                        
                nearest_obj_steps = distance_engine.meters_to_steps(nearest_obj_dist) if nearest_obj_dist < 999 else "None"
                    
                # Advanced Debug Overlay
                metrics = profiler.get_all_metrics()
                yolo_lat = metrics.get('YOLO_latency', 0.0)
                depth_lat = metrics.get('Depth_latency', 0.0)
                arch_lat = metrics.get('Arch_latency', 0.0)
                arch_fps = metrics.get('Arch_fps', 0.0)
                geom_lat = metrics.get('Geom_latency', 0.0)
                tot_lat = metrics.get('Total_latency', 0.0)
                
                nav_res = state["nav_result"]
                nav_dir = nav_res["recommended_direction"]
                safe_fw_steps = nav_res["max_safe_steps"]
                risk_state = inference_worker.risk_engine.current_state if hasattr(inference_worker, 'risk_engine') else "UNKNOWN"
                
                # Masks Overlay
                if hasattr(inference_worker, 'arch_worker') and inference_worker.arch_worker is not None:
                    _, arch_overlay = inference_worker.arch_worker.get_latest_results()
                    for ov in arch_overlay:
                        mask = ov["mask"]
                        if mask is not None:
                            colored_mask = np.zeros_like(display)
                            if ov["label"] == "doorway":
                                colored_mask[:, :] = (0, 255, 0)
                            elif ov["label"] == "door":
                                colored_mask[:, :] = (0, 0, 255)
                            elif ov["label"] == "window":
                                colored_mask[:, :] = (255, 255, 0)
                            display = np.where(mask[:, :, None] > 0.5, cv2.addWeighted(display, 0.7, colored_mask, 0.3, 0), display)
                
                # Extract confidences for debug
                wall_conf = next((obj.confidence for obj in scene_objects if obj.label == "wall"), 0.0)
                door_conf = next((obj.confidence for obj in scene_objects if obj.label == "door"), 0.0)
                dway_conf = next((obj.confidence for obj in scene_objects if obj.label == "doorway"), 0.0)
                handle_conf = next((obj.confidence for obj in scene_objects if obj.label == "door handle"), 0.0)
                
                # Temporal State
                if not state["usable"]:
                    temp_state = "DEGRADED" if time.time() - inference_worker.last_stable_time < inference_worker.temporal_cfg['track_memory_seconds'] else "UNCLEAR"
                else:
                    temp_state = "STABLE"
                
                overlay_text = [
                    f"Lat: YLO {yolo_lat:.1f} | Dpt {depth_lat:.1f} | Arc {arch_lat:.1f} | Geo {geom_lat:.1f} | Tot {tot_lat:.1f}ms",
                    f"Arch FPS: {arch_fps:.1f}",
                    f"Nearest Obj: {nearest_obj_dist if nearest_obj_dist < 999 else 0.0:.1f}m ({nearest_obj_steps} steps)",
                    f"Safe Fwd: {safe_fw_steps} steps",
                    f"Wall: {wall_conf:.2f} | Door: {door_conf:.2f} | D-way: {dway_conf:.2f} | Hndl: {handle_conf:.2f}",
                    f"TempState: {temp_state} | Risk: {risk_state}",
                    f"Nav: {nav_dir}",
                ]
                
                if state.get("footpath_events"):
                    geom = state["footpath_events"]
                    le, ce, re = geom.get("LEFT", {}).get("event", "FLAT"), geom.get("CENTER", {}).get("event", "FLAT"), geom.get("RIGHT", {}).get("event", "FLAT")
                    overlay_text.append(f"Geom L:{le} C:{ce} R:{re}")
                    
                if state.get("fused_surfaces"):
                    surf = state["fused_surfaces"]
                    # Show up to 2 surfaces
                    for s in surf[:2]:
                        overlay_text.append(f"Surf {s['corridor']}: {s['label']} ({(s['confidence']*100):.0f}%, dd={s['delta_d']:.2f})")

                # Stair detection overlay
                if state.get("stair_detections"):
                    for sd in state["stair_detections"]:
                        sx1, sy1, sx2, sy2 = sd["bbox"]
                        # Draw bounding box in magenta
                        cv2.rectangle(display, (sx1, sy1), (sx2, sy2), (255, 0, 255), 3)
                        dist_str = f"{sd['distance_m']:.1f}m (~{sd['distance_steps']}s)" if sd.get('distance_m') else "N/A"
                        stair_label = f"{sd['label']} {int(sd['confidence']*100)}% {dist_str} [{sd['corridor']}]"
                        cv2.putText(display, stair_label, (sx1, max(20, sy1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                    overlay_text.append(f"Stairs: {len(state['stair_detections'])} det")
                    stair_lat = metrics.get('Stair_latency', 0.0)
                    overlay_text.append(f"Stair Lat: {stair_lat:.1f}ms")

                
                y_offset = 60
                for txt in overlay_text:
                    cv2.putText(display, txt, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 255, 0), 2)
                    y_offset += 25
                
                cv2.imshow("Vision - Debug Mode", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('d'):
                vis.toggle()
                if not vis.enabled:
                    cv2.destroyAllWindows()
                    
    except KeyboardInterrupt:
        pass
    finally:
        if 'stair_worker' in locals():
            stair_worker.stop()
        if 'surface_worker' in locals():
            surface_worker.stop()
        if 'arch_worker' in locals():
            arch_worker.stop()
        object_worker.stop()
        inference_worker.stop()
        camera.stop()
        speech.stop()
        cv2.destroyAllWindows()
        print("[VISION] System shut down.")

if __name__ == "__main__":
    main()
