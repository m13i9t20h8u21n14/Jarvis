import os
import urllib.request
import torch
import cv2
import numpy as np
from ultralytics import YOLO

class ArchitecturalDetector:
    def __init__(self, config):
        self.model_dir = "models"
        self.model_path = os.path.join(self.model_dir, "doorway_seg_yolo26n.pt")
        self.model_url = "https://huggingface.co/perseusdg/doorway-door-people-window-seg/resolve/main/doorway_seg_yolo26n.pt"
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = (self.device == "cuda")
        
        self.step_length_m = config.get("step_length_m", 0.75)
        
        self.classes = {
            0: "doorway",
            1: "door",
            2: "people",
            3: "window",
            4: "mirror"
        }
        
        self._ensure_model()
        
        print(f"[ARCH MODEL] Loading {self.model_path} on {self.device}")
        if self.use_fp16:
            print("[ARCH MODEL] Precision: FP16")
        else:
            print("[ARCH MODEL] Precision: FP32")
            
        self.model = YOLO(self.model_path)
        
        # Warmup
        print("[ARCH MODEL] Warming up...")
        dummy_img = np.zeros((480, 640, 3), dtype=np.uint8)
        self.model.predict(dummy_img, imgsz=640, half=self.use_fp16, device=self.device, verbose=False)

    def _ensure_model(self):
        if not os.path.exists(self.model_dir):
            os.makedirs(self.model_dir)
            
        if not os.path.exists(self.model_path):
            print(f"[ARCH MODEL] Downloading specialized model from Hugging Face... ({self.model_url})")
            urllib.request.urlretrieve(self.model_url, self.model_path)
            print("[ARCH MODEL] Download complete.")

    def _box_iou(self, a, b):
        ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

    def estimate(self, frame, depth_map):
        """
        Runs YOLO26n-seg. Suppresses mirror reflections.
        Samples depth_map inside segmentation masks.
        Returns a list of dictionaries simulating TrackedObject properties.
        """
        results = self.model.predict(frame, imgsz=640, half=self.use_fp16, device=self.device, conf=0.35, verbose=False)[0]
        
        if results.boxes is None or len(results.boxes) == 0:
            return [], []
            
        boxes = results.boxes.xyxy.cpu().numpy()
        clss = results.boxes.cls.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        
        # Process masks
        masks_poly = []
        masks_bit = []
        if results.masks is not None:
            masks_bit = results.masks.data.cpu().numpy()
        
        h_d, w_d = depth_map.shape[:2]
        
        # Parse detections
        raw_dets = []
        mirrors = []
        for i in range(len(boxes)):
            c = int(clss[i])
            if c == 4: # mirror
                mirrors.append(boxes[i])
            else:
                raw_dets.append({
                    "cls": c,
                    "label": self.classes[c],
                    "box": boxes[i],
                    "conf": confs[i],
                    "mask_idx": i
                })
                
        # 1. Mirror Suppression
        valid_dets = []
        for det in raw_dets:
            is_reflection = False
            for mb in mirrors:
                # If a door/doorway is heavily inside a mirror, it's a reflection
                if self._box_iou(det["box"], mb) > 0.5:
                    is_reflection = True
                    break
            if not is_reflection:
                valid_dets.append(det)
                
        # 2. Process valid detections
        final_objects = []
        overlay_info = [] # to draw masks
        
        for det in valid_dets:
            # We ignore people since the main YOLO handles them better
            if det["label"] == "people":
                continue
                
            b = det["box"]
            x1, y1, x2, y2 = map(int, b)
            center_x = (x1 + x2) / 2
            
            # Position
            frame_w = frame.shape[1]
            if center_x < frame_w * 0.33:
                pos = "left"
            elif center_x > frame_w * 0.66:
                pos = "right"
            else:
                pos = "ahead"
                
            dist_m = 999.0
            steps = 999
            
            # Depth sampling via mask
            mask_resized = None
            if len(masks_bit) > 0:
                mask = masks_bit[det["mask_idx"]]
                mask_resized = cv2.resize(mask, (w_d, h_d), interpolation=cv2.INTER_NEAREST)
                
                # Get valid depth points inside the mask
                mask_pixels = depth_map[mask_resized > 0.5]
                # Filter out extreme values (0 or very far)
                valid_pixels = mask_pixels[(mask_pixels > 0.1) & (mask_pixels < 20.0)]
                
                if len(valid_pixels) > 50:
                    dist_m = float(np.median(valid_pixels))
                    steps = int(round(dist_m / self.step_length_m))
            
            # If no mask or mask failed, fallback to bounding box center depth
            if dist_m == 999.0:
                cx, cy = int(center_x), int((y1 + y2) / 2)
                # clamp
                cx = max(0, min(w_d - 1, cx))
                cy = max(0, min(h_d - 1, cy))
                dist_m = float(depth_map[cy, cx])
                if dist_m > 0 and dist_m < 20.0:
                    steps = int(round(dist_m / self.step_length_m))
                else:
                    dist_m = None
                    steps = None
                    
            final_objects.append({
                "label": det["label"],
                "confidence": float(det["conf"]),
                "bbox": [x1, y1, x2, y2],
                "position": pos,
                "distance_m": dist_m,
                "distance_steps": steps
            })
            
            overlay_info.append({
                "label": det["label"],
                "mask": mask_resized,
                "box": [x1, y1, x2, y2],
                "conf": det["conf"]
            })
            
        return final_objects, overlay_info
