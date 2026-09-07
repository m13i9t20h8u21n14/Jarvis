class SafetyStateMachine:
    def __init__(self, config):
        self.hysteresis_frames = config.get('state', {}).get('hysteresis_frames', 3)
        self.current_state = "CLEAR"
        self.state_counter = 0
        self.proposed_state = "CLEAR"
        
    def update(self, obstacle_scores, approaching):
        if not obstacle_scores:
            target_state = "UNCERTAIN"
        else:
            center_blocked = obstacle_scores.get("CENTER", 0.0)
            
            if center_blocked > 0.6:
                target_state = "STOP" if approaching else "BLOCKED"
            elif center_blocked > 0.3:
                target_state = "CAUTION"
            else:
                target_state = "CLEAR"
                
        if target_state == self.proposed_state:
            self.state_counter += 1
        else:
            self.proposed_state = target_state
            self.state_counter = 1
            
        if self.state_counter >= self.hysteresis_frames or target_state == "STOP":
            self.current_state = target_state
            
        return self.current_state
