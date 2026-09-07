import torch
import cv2
import numpy as np
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

class DepthEstimator:
    def __init__(self, config):
        self.repo_id = config.get("repo_id", "depth-anything/Depth-Anything-V2-Small-hf")
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        
        print(f"[VISION] Loading Depth Model Native: {self.repo_id} on {self.device}")
        
        self.image_processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.repo_id).to(self.device)
        self.model.eval()
        
        # FP16 enabled if CUDA
        self.use_fp16 = (self.device == "cuda")

        # Warmup
        print("[VISION] Running Model Warmup...")
        dummy_input = torch.randn(1, 3, 384, 384).to(self.device)
        if self.use_fp16:
            dummy_input = dummy_input.half()
            self.model = self.model.half()
            
        with torch.inference_mode():
            for _ in range(3):
                _ = self.model(dummy_input)

    def estimate(self, frame):
        if frame is None:
            return None
            
        # 1. Resize to optimal dimension to save compute (e.g. 384x384)
        orig_h, orig_w = frame.shape[:2]
        target_size = (384, 384)
        resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        
        # 2. Convert to PIL
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # 3. Preprocess
        inputs = self.image_processor(images=pil_img, return_tensors="pt").to(self.device)
        
        if self.use_fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        # 4. Inference
        with torch.inference_mode():
            outputs = self.model(**inputs)
            predicted_depth = outputs.predicted_depth
            
        # 5. Interpolate back to original resolution
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        )

        # 6. Convert to numpy (must be float32 for OpenCV compatibility)
        output = prediction.squeeze().float().cpu().numpy()
        return output
