import torch
import yaml
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self, config_pack, vocabulary_path="config/object_vocabulary.yaml"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # Load YOLO-World for open-vocabulary detection
        self.model = YOLO("yolov8s-world.pt")
        
        # Load custom classes
        custom_classes = []
        try:
            with open(vocabulary_path, 'r') as f:
                vocab = yaml.safe_load(f)
                for cat, items in vocab.items():
                    custom_classes.extend(items)
            self.model.set_classes(custom_classes)
        except Exception as e:
            print(f"[VISION] Warning: Could not load vocabulary. Defaulting to standard. Error: {e}")

        if self.device == "cuda":
            self.model.to("cuda")

    def detect_and_track(self, frame):
        """
        Runs ByteTrack on the frame.
        Returns list of results.
        """
        # Run tracking (persist across frames)
        # Use FP16 if on CUDA for maximum speed, and restrict to 640 imgsz
        half_precision = (self.device == "cuda")
        results = self.model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False, conf=0.25, half=half_precision, imgsz=416)
        return results
