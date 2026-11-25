import torch
import cv2
import numpy as np
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from PIL import Image

class DepthEstimator:
    def __init__(self, config=None, active_mode="outdoor"):
        if config is None:
            config = {}
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = (self.device == "cuda")
        self.active_mode = active_mode

        # Checkpoints for indoor and outdoor metric depth models
        indoor_repo = config.get("indoor_repo", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
        outdoor_repo = config.get("outdoor_repo", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf")
        if "repo_id" in config:
            if "indoor" in config["repo_id"].lower():
                indoor_repo = config["repo_id"]
            else:
                outdoor_repo = config["repo_id"]

        self.checkpoints = {
            "indoor": indoor_repo,
            "outdoor": outdoor_repo
        }
        self.models = {}
        self.processors = {}

        print(f"[VISION] Loading Dual Depth Models (Indoor & Outdoor) on {self.device}...")
        for mode_key, repo in self.checkpoints.items():
            print(f"[VISION] Loading {mode_key.upper()} Depth Model: {repo}")
            try:
                proc = AutoImageProcessor.from_pretrained(repo, local_files_only=True)
                mod = AutoModelForDepthEstimation.from_pretrained(repo, local_files_only=True).to(self.device)
            except Exception:
                proc = AutoImageProcessor.from_pretrained(repo)
                mod = AutoModelForDepthEstimation.from_pretrained(repo).to(self.device)
            mod.eval()
            if self.use_fp16:
                mod = mod.half()
            self.processors[mode_key] = proc
            self.models[mode_key] = mod

        # Warmup both models
        print("[VISION] Running Dual Model Warmup...")
        dummy_input = torch.randn(1, 3, 384, 384).to(self.device)
        if self.use_fp16:
            dummy_input = dummy_input.half()
        with torch.inference_mode():
            for m in self.models.values():
                for _ in range(2):
                    _ = m(dummy_input)

        print(f"[VISION] Dual models ready. Active mode: '{self.active_mode}'")

    @property
    def model(self):
        return self.models.get(self.active_mode, self.models.get("outdoor"))

    @property
    def image_processor(self):
        return self.processors.get(self.active_mode, self.processors.get("outdoor"))

    def set_mode(self, mode):
        mode = mode.lower().strip()
        if mode in self.models:
            self.active_mode = mode
            return True
        print(f"[DepthEstimator] Warning: unknown mode '{mode}', keeping '{self.active_mode}'")
        return False

    def get_mode(self):
        return self.active_mode

    def estimate(self, frame):
        """
        Estimates metric depth directly in real-world meters using the active model.
        Returns a float32 2D numpy array of metric depth in meters (height x width).
        """
        if frame is None:
            return None
            
        # 1. Resize to optimal dimension to save compute (e.g. 384x384)
        orig_h, orig_w = frame.shape[:2]
        target_size = (384, 384)
        resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
        
        # 2. Convert to PIL
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # 3. Preprocess with active processor
        inputs = self.image_processor(images=pil_img, return_tensors="pt").to(self.device)
        
        if self.use_fp16:
            inputs["pixel_values"] = inputs["pixel_values"].half()

        # 4. Inference with active model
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

        # 6. Return metric depth in meters as float32 (NO per-frame normalization in inference path)
        metric_depth = prediction.squeeze().float().cpu().numpy()
        return metric_depth

    @staticmethod
    def visualize(metric_depth, colormap=cv2.COLORMAP_INFERNO):
        """
        Normalizes metric depth to 0-255 uint8 strictly for on-screen visualization.
        Does NOT affect inference or distance calculation.
        """
        if metric_depth is None:
            return None
        vis_norm = cv2.normalize(metric_depth, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        if colormap is not None:
            return cv2.applyColorMap(vis_norm, colormap)
        return vis_norm
