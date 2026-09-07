import time
import torch
import numpy as np
from perception.vlm_engine import VLMEngine

def main():
    print("Initializing Benchmark for Phase 3 (VLM)...")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    
    vlm = VLMEngine()
    
    # Create a dummy image (e.g., solid color)
    dummy_frame = np.full((480, 640, 3), (255, 0, 0), dtype=np.uint8)
    
    print("\nBenchmarking VLM Inference (Full Frame)...")
    start = time.time()
    answer = vlm.analyze_image(dummy_frame, "What color is this image?")
    end = time.time()
    
    print(f"\nPrompt: What color is this image?")
    print(f"Response: {answer}")
    print(f"Latency: {(end - start):.2f} seconds")

if __name__ == "__main__":
    main()
