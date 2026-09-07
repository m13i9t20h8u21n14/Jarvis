import numpy as np

class ObstacleMap:
    def __init__(self, config):
        self.safety_margin = config.get('corridor', {}).get('safety_margin_px', 50)
        
    def generate(self, processed_depth, free_space_mask):
        if processed_depth is None or free_space_mask is None:
            return None
            
        h, w = processed_depth.shape
        w3 = w // 3
        
        regions = {
            "LEFT": free_space_mask[:, 0:w3],
            "CENTER": free_space_mask[:, w3:2*w3],
            "RIGHT": free_space_mask[:, 2*w3:w]
        }
        
        obstacle_scores = {}
        for name, region in regions.items():
            blocked_pixels = np.count_nonzero(region == 0)
            total_pixels = region.size
            obstacle_scores[name] = blocked_pixels / max(1, total_pixels)
            
        return obstacle_scores
