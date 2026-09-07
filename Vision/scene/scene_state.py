import time
import threading
import os

class TrackedObject:
    def __init__(self, track_id, label, confidence, bbox, position, distance, motion="stationary"):
        self.track_id = track_id
        self.label = label
        self.confidence = confidence
        self.bbox = bbox # [x1, y1, x2, y2]
        self.position = position # e.g. "slightly left"
        self.distance = distance # in meters approx
        self.motion = motion
        self.last_seen = time.time()
        self.announced_at = 0.0
        self.distance_history = [distance] if distance else []

class SceneState:
    def __init__(self):
        self.objects = {}
        self.lock = threading.Lock()
        self.grace_period = 2.0 # seconds to keep object if missed

    def update_objects(self, new_objects):
        with self.lock:
            current_time = time.time()
            
            # Update or Add
            for obj in new_objects:
                if obj.track_id in self.objects:
                    old_obj = self.objects[obj.track_id]
                    # Preserve announcement time and history
                    obj.announced_at = old_obj.announced_at
                    
                    obj.distance_history = old_obj.distance_history.copy()
                    if obj.distance is not None:
                        obj.distance_history.append(obj.distance)
                        if len(obj.distance_history) > 10:
                            obj.distance_history.pop(0)
                            
                        # Calculate approach trend
                        if len(obj.distance_history) >= 3:
                            start = sum(obj.distance_history[:3])/len(obj.distance_history[:3])
                            end = sum(obj.distance_history[-3:])/len(obj.distance_history[-3:])
                            if start - end > 0.3: # moved 30cm closer over history
                                obj.motion = "approaching"
                            elif end - start > 0.3:
                                obj.motion = "receding"
                            else:
                                obj.motion = "stationary"
                                
                self.objects[obj.track_id] = obj

            # Clean up missing
            to_remove = []
            for track_id, obj in self.objects.items():
                if current_time - obj.last_seen > self.grace_period:
                    to_remove.append(track_id)
            
            for track_id in to_remove:
                del self.objects[track_id]

    def get_objects(self):
        with self.lock:
            # Return list of valid objects
            return list(self.objects.values())

    def get_visual_context(self):
        with self.lock:
            if not self.objects:
                return "No notable objects detected."
            
            descriptions = []
            for track_id, obj in self.objects.items():
                dist_str = f"at {obj.distance:.1f} meters" if obj.distance else "distance unknown"
                descriptions.append(f"A {obj.label} located {obj.position}, {dist_str}.")
            
            return " ".join(descriptions)
