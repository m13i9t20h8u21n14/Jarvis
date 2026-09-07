import numpy as np
from collections import deque
import yaml
import os

class SurfaceFusionEngine:
    """
    Fuses RGB Semantic Surface detections with Metric Depth data.
    Provides temporal consistency and validates semantic claims with 
    hard geometric proofs.
    """
    def __init__(self, config=None):
        self.history_max_len = 15 # 0.5s at 30fps
        self.surface_history = deque(maxlen=self.history_max_len)
        self.min_temporal_frames = 6 # Require consistency
        
        # Load Ontology Mapping
        self.label_mapping = {}
        mapping_path = os.path.join(os.path.dirname(__file__), "..", "datasets", "label_mapping.yaml")
        if os.path.exists(mapping_path):
            with open(mapping_path, 'r') as f:
                data = yaml.safe_load(f)
                if 'dataset_mappings' in data:
                    # We combine mappings from all our surface datasets
                    if 'SurDis' in data['dataset_mappings']:
                        self.label_mapping.update(data['dataset_mappings']['SurDis'])
                    if 'L_AVATeD' in data['dataset_mappings']:
                        self.label_mapping.update(data['dataset_mappings']['L_AVATeD'])

    def _map_label(self, raw_label):
        """Map raw dataset label to Unified Ontology."""
        return self.label_mapping.get(raw_label, raw_label.upper())

    def process(self, semantic_surfaces, depth_map):
        fused_surfaces = []
        
        for surface in semantic_surfaces:
            raw_label = surface['label']
            semantic_conf = surface['confidence']
            mask = surface['mask']
            
            mapped_label = self._map_label(raw_label)
            
            # --- 1. Depth Validation ---
            if depth_map is not None and np.any(mask):
                y_indices, x_indices = np.where(mask)
                bottom_y = np.max(y_indices)
                
                # Sample depth inside the bottom of the mask
                inside_mask = (y_indices > bottom_y - 20)
                inside_y = y_indices[inside_mask]
                inside_x = x_indices[inside_mask]
                
                if len(inside_y) > 0:
                    depth_inside = np.median(depth_map[inside_y, inside_x])
                    
                    # Sample depth just below the mask (foreground approach)
                    below_y = np.clip(bottom_y + 20, 0, depth_map.shape[0] - 1)
                    depth_below = np.median(depth_map[below_y, inside_x])
                    
                    # Positive delta means surface is further away (e.g. drop)
                    delta_d = depth_inside - depth_below
                    
                    # Check semantic claim vs geometric reality
                    geom_conf = 0.5
                    if "DOWN" in mapped_label or "DROP" in mapped_label:
                        if delta_d > 0.1: # Real drop
                            geom_conf = 0.9
                        elif delta_d < -0.05: # Contradiction: it goes up
                            geom_conf = 0.1
                    elif "UP" in mapped_label or "RISE" in mapped_label:
                        if delta_d < -0.1: # Real rise (depth decreases)
                            geom_conf = 0.9
                        elif delta_d > 0.05: # Contradiction: it drops
                            geom_conf = 0.1
                            
                    # Override class if geometry is extreme
                    if delta_d > 0.50:
                        mapped_label = "DROP_OFF"
                        geom_conf = 1.0
                        
                    # Configurable weighting (Geometry takes precedence for safety)
                    fusion_score = (semantic_conf * 0.3) + (geom_conf * 0.7)
                else:
                    fusion_score = semantic_conf
                    delta_d = 0.0
            else:
                fusion_score = semantic_conf
                delta_d = 0.0
                
            # Filter low confidence artifacts
            if fusion_score < 0.4:
                continue
                
            # --- 2. Corridor Assignment ---
            img_width = mask.shape[1]
            x_center = (surface['bbox'][0] + surface['bbox'][2]) / 2
            
            if x_center < img_width * 0.33:
                corridor = "LEFT"
            elif x_center > img_width * 0.66:
                corridor = "RIGHT"
            else:
                corridor = "CENTER"
                
            fused_surfaces.append({
                "label": mapped_label,
                "confidence": fusion_score,
                "corridor": corridor,
                "bbox": surface['bbox'],
                "delta_d": delta_d
            })
            
        # --- 3. Temporal Tracking ---
        self.surface_history.append(fused_surfaces)
        return self._get_stable_surfaces()
        
    def _get_stable_surfaces(self):
        if not self.surface_history:
            return []
            
        recent_labels = {}
        for frame_surfaces in self.surface_history:
            for s in frame_surfaces:
                key = f"{s['corridor']}_{s['label']}"
                if key not in recent_labels:
                    recent_labels[key] = {"count": 0, "latest": s}
                recent_labels[key]["count"] += 1
                recent_labels[key]["latest"] = s
                
        stable = []
        for key, data in recent_labels.items():
            s = data["latest"]
            # Fast-track massive drops
            if s["label"] == "DROP_OFF" and s["confidence"] > 0.8:
                stable.append(s)
            elif data["count"] >= self.min_temporal_frames:
                stable.append(s)
                
        return stable
