import time
import cv2
import yaml
import torch
import numpy as np

from perception.depth import DepthEstimator
from perception.object_detector import ObjectDetector

def main():
    print("Initializing Benchmark for Phase 2...")
    config_pack = {'models': yaml.safe_load(open('config/models.yaml', 'r'))}
    vocab = yaml.safe_load(open('config/object_vocabulary.yaml', 'r'))
    
    # Load both models
    print("\nLoading Depth Anything V2...")
    depth_estimator = DepthEstimator(config_pack['models']['depth_model'])
    
    print("\nLoading YOLO-World...")
    object_detector = ObjectDetector(config_pack, vocab)
    
    print("\n--- PERFORMANCE BENCHMARK ---")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    print("\nBenchmarking Object Detection (100 iterations)...")
    start = time.time()
    for _ in range(100):
        _ = object_detector.detect_and_track(dummy_frame)
    end = time.time()
    
    avg_ms = ((end - start) / 100.0) * 1000
    print(f"Average YOLO-World Inference + Tracking Latency: {avg_ms:.2f} ms ({1000/avg_ms:.1f} FPS)")

if __name__ == "__main__":
    main()
