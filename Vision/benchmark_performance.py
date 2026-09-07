import time
import argparse
import yaml
import torch
from perception.depth import DepthEstimator
from perception.image_quality import ImageQualityChecker
from perception.enhancement import LowLightEnhancer
import cv2
import numpy as np

def main():
    print("Initializing Benchmark...")
    config = yaml.safe_load(open('config/models.yaml', 'r'))
    
    estimator = DepthEstimator(config['depth_model'])
    enhancer = LowLightEnhancer()
    quality = ImageQualityChecker()
    
    print("\n--- PERFORMANCE BENCHMARK ---")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        
    dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    print("\nBenchmarking Depth Inference (100 iterations)...")
    start = time.time()
    for _ in range(100):
        _ = estimator.estimate(dummy_frame)
    end = time.time()
    
    avg_ms = ((end - start) / 100.0) * 1000
    print(f"Average Depth Inference Latency: {avg_ms:.2f} ms ({1000/avg_ms:.1f} FPS)")
    
    print("\nBenchmarking Enhancement (100 iterations)...")
    start = time.time()
    for _ in range(100):
        _ = enhancer.enhance(dummy_frame, 0.8)
    end = time.time()
    
    avg_ms_enh = ((end - start) / 100.0) * 1000
    print(f"Average Enhancement Latency: {avg_ms_enh:.2f} ms")

if __name__ == "__main__":
    main()
