import time

class SpeechDecisionEngine:
    def __init__(self, speech_engine):
        self.speech = speech_engine
        
        # Track memory of what we've announced
        # Format: track_id -> {"last_announced": timestamp, "last_distance": float, "state": string}
        self.memory = {}
        
        # Thresholds
        self.critical_distance_threshold = 1.0 # 1 meter
        self.escalation_distance_delta = 1.5 # 1.5 meters closer

    def process(self, scene_objects):
        current_time = time.time()
        
        for obj in scene_objects:
            if obj.distance is None:
                continue
                
            track_id = obj.track_id
            dist = obj.distance
            
            # Check if critical danger (bypasses memory cooldown)
            if dist < self.critical_distance_threshold and obj.position == "ahead":
                # Ensure we don't spam critical warnings every 0.1s, give a 3s cooldown
                mem = self.memory.get(track_id, {})
                if current_time - mem.get("last_announced", 0) > 3.0:
                    self.speech.speak(f"Stop. {obj.label} directly ahead.", is_emergency=True)
                    self.memory[track_id] = {
                        "last_announced": current_time,
                        "last_distance": dist,
                        "state": "CRITICAL"
                    }
                continue

            # Standard Logic
            if track_id not in self.memory:
                # NEW OBJECT
                # Is it highly relevant? (Close and in path)
                if dist < 4.0 and obj.position == "ahead":
                    self.speech.speak(f"Warning: {obj.label} ahead.", is_emergency=False)
                    self.memory[track_id] = {
                        "last_announced": current_time,
                        "last_distance": dist,
                        "state": "WARNING"
                    }
                else:
                    # Ignore normal new objects out of path or far away
                    self.memory[track_id] = {
                        "last_announced": 0, # Never spoken
                        "last_distance": dist,
                        "state": "SAFE"
                    }
            else:
                # EXISTING OBJECT
                mem = self.memory[track_id]
                last_dist = mem["last_distance"]
                
                # Check for significant closure
                if last_dist - dist > self.escalation_distance_delta:
                    # Object got significantly closer
                    if dist < 2.5 and obj.position == "ahead":
                        self.speech.speak(f"{obj.label} approaching.", is_emergency=False)
                        self.memory[track_id] = {
                            "last_announced": current_time,
                            "last_distance": dist,
                            "state": "WARNING"
                        }
                    else:
                        # Update distance quietly
                        self.memory[track_id]["last_distance"] = dist
                elif dist - last_dist > 1.0:
                    # Object moved away
                    if mem["state"] != "SAFE":
                        self.memory[track_id]["state"] = "SAFE"
                    self.memory[track_id]["last_distance"] = dist

        # Cleanup memory for objects that disappeared for more than 30s
        track_ids = [o.track_id for o in scene_objects]
        keys_to_remove = []
        for tid, mem in self.memory.items():
            if tid not in track_ids:
                if current_time - mem.get("last_announced", current_time) > 30.0:
                    keys_to_remove.append(tid)
        
        for k in keys_to_remove:
            del self.memory[k]
