import numpy as np
import cv2

class SurfaceDetector:
    """
    High-Accuracy Surface Discontinuity Detection System.
    This module runs a semantic model (e.g. YOLOv8-seg trained on SurDis)
    to find masks for stairs, steps, drops, and slopes in the RGB frame.
    """
    def __init__(self, config=None):
        if config is None:
            config = {}
            
        self.model_path = config.get('model_path', 'models/surface_seg.pt')
        self.conf_threshold = config.get('confidence_threshold', 0.5)
        self.device = config.get('device', 'cuda')
        
        self.model = None
        
        # We will dynamically load Ultralytics YOLO if the weights exist
        try:
            import os
            if os.path.exists(self.model_path):
                from ultralytics import YOLO
                print(f"[SURFACE DETECTOR] Loading semantic model: {self.model_path}")
                self.model = YOLO(self.model_path)
                self.model.to(self.device)
            else:
                print(f"[SURFACE DETECTOR] Model {self.model_path} not found. Running in geometry-only mode.")
        except ImportError:
            print("[SURFACE DETECTOR] ultralytics not installed. Running in geometry-only mode.")

    def estimate(self, rgb_frame):
        """
        Detects surface discontinuities in the RGB frame.
        
        Returns:
            list of dicts containing:
            - label (str): Mapped ontology class (e.g. STEP_DOWN, DROP_OFF)
            - confidence (float): Semantic confidence
            - bbox (list): [x1, y1, x2, y2]
            - mask (np.ndarray): Boolean mask where the surface is located
        """
        if self.model is None:
            return []
            
        results = self.model.predict(rgb_frame, conf=self.conf_threshold, verbose=False)
        
        surfaces = []
        for result in results:
            if result.masks is None or result.boxes is None:
                continue
                
            for i, (box, mask) in enumerate(zip(result.boxes, result.masks.data)):
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                
                # Retrieve class name from the model's vocabulary
                raw_label = self.model.names[cls_id].lower()
                
                # Convert PyTorch mask tensor to numpy boolean mask matching frame size
                mask_np = mask.cpu().numpy()
                mask_resized = cv2.resize(mask_np, (rgb_frame.shape[1], rgb_frame.shape[0])) > 0.5
                
                bbox = box.xyxy[0].cpu().numpy().astype(int).tolist()
                
                surfaces.append({
                    "label": raw_label,
                    "confidence": conf,
                    "bbox": bbox,
                    "mask": mask_resized
                })
                
        return surfaces
