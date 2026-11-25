"""Benchmark: measure depth estimation FPS over 100 frames with a synthetic input."""
import time
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from perception.depth import DepthEstimator
from perception.distance_engine import DistanceEngine

# ---- init ----
print("=== Depth Pipeline FPS Benchmark ===")
estimator = DepthEstimator({})
dist_engine = DistanceEngine({})

# synthetic 480p BGR frame
frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

N = 100
times = []

print(f"Running {N} frames...")
for i in range(N):
    t0 = time.perf_counter()
    raw = estimator.estimate(frame)
    # simulate what assistant.py does: extract depth_val (25th percentile for metric depth) -> meters -> steps
    depth_val = float(np.percentile(raw, 25))
    meters = dist_engine.raw_depth_to_meters(depth_val)
    steps = dist_engine.meters_to_steps(meters)
    t1 = time.perf_counter()
    times.append(t1 - t0)

avg = sum(times) / len(times)
worst = max(times)
best = min(times)
print(f"\nResults over {N} frames:")
print(f"  Average: {1/avg:.1f} FPS  ({avg*1000:.1f} ms/frame)")
print(f"  Best:    {1/best:.1f} FPS  ({best*1000:.1f} ms/frame)")
print(f"  Worst:   {1/worst:.1f} FPS ({worst*1000:.1f} ms/frame)")
print(f"\nModel: {estimator.repo_id}")
print(f"Device: {estimator.device}")
print(f"FP16: {estimator.use_fp16}")
print(f"Output dtype: {raw.dtype}, shape: {raw.shape}, range: [{raw.min()}, {raw.max()}]")

