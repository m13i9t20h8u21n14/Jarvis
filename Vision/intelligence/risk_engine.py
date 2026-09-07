import time

class RiskEngine:
    def __init__(self, speech_engine, config):
        self.speech = speech_engine
        
        step_config = config.get('steps', {})
        self.warning_steps = step_config.get('warning_distance_steps', 5)
        self.danger_steps = step_config.get('danger_distance_steps', 3)
        self.critical_steps = step_config.get('critical_distance_steps', 1)
        self.cooldown = step_config.get('speech_cooldown_seconds', 2.0)
        
        self.current_state = "SAFE"
        self.last_speech_time = 0.0
        self.last_speech_text = ""
        self.last_max_safe_steps = -1

    def process(self, nav_result, scene_objects, corridor_data, footpath_events=None, fused_surfaces=None, stair_detections=None):
        target_state = "SAFE"
        speech_text = ""
        is_emergency = False
        
        max_safe_steps = nav_result.get("max_safe_steps", 0)
        best_dir = nav_result.get("recommended_direction", "NONE")
        stop_required = nav_result.get("stop_required", False)
        center_steps = corridor_data.get("CENTER", {}).get("safe_steps", 999) if corridor_data else 999
        
        # 1. Base Free Space Analysis (from corridors)
        if stop_required:
            target_state = "CRITICAL"
            speech_text = "STOP."
            is_emergency = True
        else:
            if center_steps <= self.danger_steps:
                target_state = "DANGER"
                if best_dir == "LEFT":
                    speech_text = f"Obstacle ahead in {center_steps} steps. Move left."
                elif best_dir == "RIGHT":
                    speech_text = f"Obstacle ahead in {center_steps} steps. Move right."
                else:
                    speech_text = f"Obstacle ahead in {center_steps} steps."
            elif center_steps <= self.warning_steps:
                target_state = "WARNING"
                speech_text = f"Obstacle ahead in about {center_steps} steps."
            else:
                target_state = "SAFE"
                speech_text = f"Path clear for about {center_steps} steps." if center_steps < 100 else "Path clear."

        # 2. Geometry Priority overrides generic obstacles
        if footpath_events:
            center_event = footpath_events.get("CENTER", {}).get("event", "FLAT_SURFACE")
            center_dist = footpath_events.get("CENTER", {}).get("distance", 999.0)
            c_steps = int(round(center_dist / 0.75))
            
            if center_event == "DROP_OFF":
                target_state = "CRITICAL"
                speech_text = "STOP. Drop ahead."
                is_emergency = True
            elif center_event == "STEP_DOWN" and c_steps <= self.danger_steps and target_state != "CRITICAL":
                target_state = "WARNING"
                speech_text = f"Step down in {c_steps} steps."
            elif center_event == "STEP_UP" and c_steps <= self.danger_steps and target_state != "CRITICAL":
                target_state = "WARNING"
                speech_text = f"Step up in {c_steps} steps."

        # 3. YOLO Object Priority
        door_handle = None
        for obj in scene_objects:
            if obj.label == "door handle":
                door_handle = obj.position
                break

        for obj in scene_objects:
            if obj.position == "ahead" and obj.distance is not None:
                obj_steps = int(round(obj.distance / 0.75))
                
                if obj.label == "window":
                    continue
                    
                if obj.label in ["pothole", "surface_damage", "uneven_surface"]:
                    if obj_steps <= self.danger_steps and target_state not in ["CRITICAL", "DANGER"]:
                        target_state = "WARNING"
                        speech_text = f"{obj.label.replace('_', ' ').capitalize()} in {obj_steps} steps."
                    continue
                    
                if obj.label == "doorway":
                    if center_steps > obj_steps and target_state == "SAFE":
                        speech_text = "Opening ahead."
                    continue

                if obj_steps <= self.critical_steps:
                    target_state = "CRITICAL"
                    speech_text = "STOP."
                    is_emergency = True
                    break
                    
                obj_name = obj.label.capitalize() if obj.label in ["wall", "door"] else "Obstacle"
                
                handle_txt = ""
                if obj.label == "door" and door_handle:
                    if "left" in door_handle: handle_txt = " Handle on the left."
                    elif "right" in door_handle: handle_txt = " Handle on the right."
                    
                if obj_steps <= self.danger_steps and target_state != "CRITICAL":
                    target_state = "DANGER"
                    if hasattr(obj, 'motion') and obj.motion == "approaching" and obj.label not in ["wall", "door"]:
                        speech_text = f"{obj.label} approaching."
                    else:
                        speech_text = f"{obj_name} ahead in {obj_steps} steps.{handle_txt}"
                    is_emergency = False
                    
                elif obj_steps <= self.warning_steps and target_state == "SAFE":
                    target_state = "WARNING"
                    speech_text = f"{obj_name} ahead in {obj_steps} steps.{handle_txt}"

        # 4. Fused Semantic Surface Priority
        if fused_surfaces:
            for s in fused_surfaces:
                if s["corridor"] != "CENTER":
                    continue
                    
                s_label = s["label"]
                s_steps = 2
                
                if s_label == "DROP_OFF":
                    target_state = "CRITICAL"
                    speech_text = "STOP. Drop ahead."
                    is_emergency = True
                    break
                    
                elif s_label == "OPEN_DRAIN":
                    if target_state != "CRITICAL":
                        target_state = "CRITICAL"
                        speech_text = "STOP. Open drain."
                        is_emergency = True
                        
                elif s_label in ["STEP_DOWN", "DROP"]:
                    if target_state not in ["CRITICAL"]:
                        target_state = "DANGER"
                        speech_text = f"Step down ahead in about {s_steps} steps."
                        
                elif s_label in ["STEP_UP", "RISE"]:
                    if target_state not in ["CRITICAL"]:
                        target_state = "WARNING"
                        speech_text = f"Step up ahead in about {s_steps} steps."

        # 5. Dedicated Stair Detector Priority
        # Safety: DROP_OFF > DROP > STAIRS_DOWN > STEP_DOWN > OPEN_DRAIN > OBSTACLE > STAIRS_UP > STEP_UP > SLOPE
        if stair_detections:
            for sd in stair_detections:
                if sd["corridor"] != "CENTER":
                    if sd["corridor"] == "LEFT" and sd["label"] == "STAIRS_DOWN":
                        if target_state not in ["CRITICAL", "DANGER"]:
                            target_state = "WARNING"
                            speech_text = "Stairs down on the left."
                    elif sd["corridor"] == "RIGHT" and sd["label"] == "STAIRS_DOWN":
                        if target_state not in ["CRITICAL", "DANGER"]:
                            target_state = "WARNING"
                            speech_text = "Stairs down on the right."
                    continue
                    
                st_label = sd["label"]
                st_steps = sd.get("distance_steps")
                
                dist_str = f"about {st_steps} steps away" if st_steps else "ahead"
                
                if st_label == "STAIRS_DOWN":
                    if target_state != "CRITICAL":
                        target_state = "DANGER"
                        speech_text = f"Stairs going down {dist_str}."
                        is_emergency = False
                        
                elif st_label == "STAIRS_UP":
                    if target_state not in ["CRITICAL", "DANGER"]:
                        target_state = "WARNING"
                        speech_text = f"Stairs going up {dist_str}."
                        is_emergency = False
                        
                elif st_label == "STAIRS_SIDE":
                    if target_state == "SAFE":
                        speech_text = "Staircase nearby."

        # State transitions & Cooldown logic
        current_time = time.time()
        
        state_escalated = (self._rank(target_state) > self._rank(self.current_state))
        state_resolved = (self.current_state in ["WARNING", "DANGER", "CRITICAL"] and target_state == "SAFE")
        
        should_speak = False
        if target_state == "CRITICAL":
            should_speak = True
        elif state_escalated:
            should_speak = True
        elif state_resolved:
            should_speak = True
        elif target_state == "DANGER" and speech_text != self.last_speech_text and (current_time - self.last_speech_time) > self.cooldown:
             should_speak = True
        
        if should_speak:
            self.speech.speak(speech_text, is_emergency=is_emergency)
            self.last_speech_time = current_time
            self.last_speech_text = speech_text
            self.last_max_safe_steps = max_safe_steps
                
        self.current_state = target_state

    def _rank(self, state):
        ranks = {"SAFE": 0, "WARNING": 1, "DANGER": 2, "CRITICAL": 3}
        return ranks.get(state, 0)
