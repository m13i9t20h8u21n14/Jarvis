import os
import urllib.request
import torch
import cv2
import numpy as np
from collections import deque
import time

class StairDetector:
    """
    Dedicated Staircase Detector using a specialized YOLOv8n model.
    
    Trained on the StairVision dataset (Yesh492/stair-detection-training)
    with 3 classes:
        0: Ascending  -> STAIRS_UP
        1: Descending -> STAIRS_DOWN
        2: Side View  -> STAIRS_SIDE
    
    This module is ISOLATED from the general YOLOv8 object detector.
    It uses the same camera frame but runs its own YOLO model.
    """
    
    # Class ID to our unified ontology
    CLASS_MAP = {
        0: "STAIRS_UP",    # Ascending
        1: "STAIRS_DOWN",  # Descending
        2: "STAIRS_SIDE",  # Side View
    }
    
    # Reverse: raw YOLO class names -> our ontology
    LABEL_MAP = {
        "ascending": "STAIRS_UP",
        "descending": "STAIRS_DOWN",
        "side view": "STAIRS_SIDE",
        "side_view": "STAIRS_SIDE",
        "sideview": "STAIRS_SIDE",
        "stairs": "STAIRS_UP",  # Fallback for single-class models
    }
    
    def __init__(self, config=None):
        if config is None:
            config = {}
            
        self.model_dir = os.path.join("models", "stair_detector")
        self.model_path = os.path.join(self.model_dir, "best.pt")
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = (self.device == "cuda")
        
        self.conf_threshold = config.get("stair_confidence", 0.55)
        self.step_length_m = config.get("step_length_m", 0.75)
        
        # Temporal confirmation
        self.temporal_window = config.get("temporal_window", 10)  # ~0.5s at 20fps
        self.min_confirmations = config.get("min_confirmations", 3)
        self.detection_history = deque(maxlen=self.temporal_window)
        
        self.model = None
        self._load_model()
        
    def _load_model(self):
        """Load the stair detection model if weights exist."""
        os.makedirs(self.model_dir, exist_ok=True)
        
        if not os.path.exists(self.model_path):
            print(f"[STAIR DETECTOR] No weights found at {self.model_path}")
            print(f"[STAIR DETECTOR] Running in geometry-only fallback mode.")
            print(f"[STAIR DETECTOR] To enable: train StairVision model and place best.pt in {self.model_dir}/")
            return
            
        try:
            from ultralytics import YOLO
            print(f"[STAIR DETECTOR] Loading {self.model_path} on {self.device}")
            self.model = YOLO(self.model_path)
            
            # Log discovered classes
            if hasattr(self.model, 'names'):
                print(f"[STAIR DETECTOR] Model classes: {self.model.names}")
            
            if self.use_fp16:
                print("[STAIR DETECTOR] Precision: FP16")
                
            # Warmup
            print("[STAIR DETECTOR] Warming up...")
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, imgsz=640, half=self.use_fp16, 
                             device=self.device, conf=self.conf_threshold, verbose=False)
            print("[STAIR DETECTOR] Ready.")
            
        except Exception as e:
            print(f"[STAIR DETECTOR] Failed to load model: {e}")
            self.model = None
            
    def _map_label(self, raw_label):
        """Map raw YOLO class name to unified ontology."""
        raw_lower = raw_label.lower().strip()
        if raw_lower in self.LABEL_MAP:
            return self.LABEL_MAP[raw_lower]
        # Try partial matching
        for key, mapped in self.LABEL_MAP.items():
            if key in raw_lower or raw_lower in key:
                return mapped
        return "STAIRS_UP"  # Conservative default
    
    def detect(self, frame, depth_map=None):
        """
        Run stair detection on a single frame.
        
        Returns list of raw detections (before temporal filtering):
        [
            {
                "label": "STAIRS_DOWN",
                "confidence": 0.92,
                "bbox": [x1, y1, x2, y2],
                "corridor": "CENTER",
                "distance_m": 2.1,
                "distance_steps": 3
            }
        ]
        """
        if self.model is None:
            return []
            
        results = self.model.predict(
            frame, imgsz=640, half=self.use_fp16,
            device=self.device, conf=self.conf_threshold, verbose=False
        )
        
        detections = []
        for result in results:
            if result.boxes is None:
                continue
                
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                bbox = box.xyxy[0].cpu().numpy().astype(int).tolist()
                x1, y1, x2, y2 = bbox
                
                # Get raw label from model, map to our ontology
                raw_label = self.model.names.get(cls_id, f"class_{cls_id}")
                mapped_label = self._map_label(raw_label)
                
                # Walking corridor assignment
                frame_w = frame.shape[1]
                center_x = (x1 + x2) / 2
                if center_x < frame_w * 0.33:
                    corridor = "LEFT"
                elif center_x > frame_w * 0.66:
                    corridor = "RIGHT"
                else:
                    corridor = "CENTER"
                
                # Depth-based distance estimation
                distance_m = None
                distance_steps = None
                
                if depth_map is not None:
                    # Sample depth inside the bounding box
                    dy1 = max(0, y1)
                    dy2 = min(depth_map.shape[0], y2)
                    dx1 = max(0, x1)
                    dx2 = min(depth_map.shape[1], x2)
                    
                    if dy2 > dy1 and dx2 > dx1:
                        region = depth_map[dy1:dy2, dx1:dx2]
                        valid = region[(region > 0.1) & (region < 20.0)]
                        
                        if len(valid) > 20:
                            distance_m = float(np.median(valid))
                            distance_steps = max(1, int(round(distance_m / self.step_length_m)))
                
                detections.append({
                    "label": mapped_label,
                    "raw_label": raw_label,
                    "confidence": conf,
                    "bbox": bbox,
                    "corridor": corridor,
                    "distance_m": distance_m,
                    "distance_steps": distance_steps
                })
        
        return detections
    
    def detect_with_temporal(self, frame, depth_map=None):
        """
        Run detection + temporal confirmation.
        
        Returns only temporally-confirmed detections.
        Exception: very high confidence (>0.85) STAIRS_DOWN bypasses temporal for safety.
        """
        raw_dets = self.detect(frame, depth_map)
        
        # Add to history
        self.detection_history.append(raw_dets)
        
        # Count consistent detections
        label_counts = {}  # key: (corridor, label) -> count
        latest_det = {}    # key: (corridor, label) -> latest detection dict
        
        for frame_dets in self.detection_history:
            seen_this_frame = set()
            for d in frame_dets:
                key = (d["corridor"], d["label"])
                if key not in seen_this_frame:
                    seen_this_frame.add(key)
                    label_counts[key] = label_counts.get(key, 0) + 1
                    latest_det[key] = d
        
        confirmed = []
        for key, count in label_counts.items():
            det = latest_det[key]
            
            # Fast-track: dangerous descending stairs with very high confidence
            if det["label"] == "STAIRS_DOWN" and det["confidence"] > 0.85:
                confirmed.append(det)
            elif count >= self.min_confirmations:
                confirmed.append(det)
        
        return confirmed
    
    @property
    def is_available(self):
        """Whether the stair detector model is loaded and ready."""
        return self.model is not None
