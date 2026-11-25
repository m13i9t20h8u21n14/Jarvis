import time

class MockAlertSystem:
    def __init__(self, mode="new"):
        self.mode = mode
        # Constants
        self.HAZARD_COOLDOWN = 1.5
        self.REPEAT_COOLDOWN = 8.0
        self.URGENT_STEPS = 2
        self.warning_cooldown = 4.0 # For old mode

        self.last_hazard_time = -999.0
        self.last_clear_time = -999.0
        self.last_warning_time = -999.0 # For old mode

        self.last_spoken_obstacle = ""
        self.last_spoken_distance = 0
        self.last_spoken_is_urgent = False

        self.spoken_messages = []
        self.clear_queue_calls = []

    def process_frame_state(self, current_time, obstacle_detected, obstacle_type="", distance_steps=0, safe_floor_mask=True):
        if self.mode == "new":
            if obstacle_detected:
                is_new_obstacle = (
                    (obstacle_type != self.last_spoken_obstacle)
                    or (abs(distance_steps - self.last_spoken_distance) > 1)
                    or (not self.last_spoken_is_urgent and distance_steps <= self.URGENT_STEPS)
                )

                is_urgent_hazard = (distance_steps <= self.URGENT_STEPS)
                should_speak = False

                if is_urgent_hazard and (is_new_obstacle or (current_time - self.last_hazard_time > 2.0)):
                    should_speak = True
                    self.clear_queue_calls.append(current_time)
                elif is_new_obstacle and (current_time - self.last_hazard_time > self.HAZARD_COOLDOWN):
                    should_speak = True
                elif (not is_new_obstacle) and (current_time - self.last_hazard_time > self.REPEAT_COOLDOWN):
                    should_speak = True

                if should_speak:
                    msg = f"Stop. {obstacle_type.capitalize()} ahead. {distance_steps} steps."
                    self.spoken_messages.append((current_time, msg))
                    self.last_hazard_time = current_time
                    self.last_spoken_obstacle = obstacle_type
                    self.last_spoken_distance = distance_steps
                    self.last_spoken_is_urgent = is_urgent_hazard
            else:
                if safe_floor_mask:
                    # REFINED "Path is clear" logic:
                    # (a) first clear after a hazard (3s grace)
                    # (b) periodic repeat (10s limit)
                    can_speak_first_clear = (self.last_spoken_obstacle != "Clear" and (current_time - self.last_hazard_time >= 3.0))
                    can_speak_repeat_clear = (self.last_spoken_obstacle == "Clear" and (current_time - self.last_clear_time >= 10.0))

                    if can_speak_first_clear or can_speak_repeat_clear:
                        msg = "Path is clear."
                        self.spoken_messages.append((current_time, msg))
                        self.last_clear_time = current_time
                        self.last_spoken_obstacle = "Clear"
                        self.last_spoken_distance = 0
                        self.last_spoken_is_urgent = False
        else:
            # Old single-timer logic
            if obstacle_detected:
                is_new_obstacle = (obstacle_type != self.last_spoken_obstacle or abs(distance_steps - self.last_spoken_distance) > 1)
                if (current_time - self.last_warning_time > self.warning_cooldown and is_new_obstacle) or (current_time - self.last_warning_time > 20.0):
                    msg = f"Stop. {obstacle_type.capitalize()} ahead. {distance_steps} steps."
                    self.spoken_messages.append((current_time, msg))
                    self.last_warning_time = current_time
                    self.last_spoken_obstacle = obstacle_type
                    self.last_spoken_distance = distance_steps
                    if distance_steps <= 2:
                        self.clear_queue_calls.append(current_time)
            else:
                if safe_floor_mask:
                    if self.last_spoken_obstacle != "Clear" or (current_time - self.last_warning_time > 10.0):
                        if current_time - self.last_warning_time > 3.0:
                            msg = "Path is clear."
                            self.spoken_messages.append((current_time, msg))
                            self.last_spoken_obstacle = "Clear"
                            self.last_spoken_distance = 0
                            self.last_warning_time = current_time

def run_test_suite(mode):
    system = MockAlertSystem(mode=mode)
    # The refined sequence:
    sequence = [
        (0.0, True, "person", 3),   # t=0.0 person, 3 steps   → SPOKEN
        (3.5, False, "", 0),        # t=3.5 no obstacle       → "Path is clear" SPOKEN (3.5s >= 3.0s since hazard)
        (4.0, True, "car", 4),      # t=4.0 car, 4 steps      → SPOKEN (new hazard)
        (4.5, True, "car", 4),      # t=4.5 car, 4 steps      → NOT spoken
        (5.0, True, "car", 2),      # t=5.0 car, 2 steps      → SPOKEN (urgent)
        (5.5, True, "car", 2),      # t=5.5 car, 2 steps      → NOT spoken
        (7.5, True, "car", 2),      # t=7.5 car, 2 steps      → SPOKEN (urgent repeat)
        (8.0, False, "", 0),        # t=8.0 no obstacle       → "Path is clear" NOT spoken (< 3s since hazard)
        (11.0, False, "", 0),       # t=11.0 no obstacle      → "Path is clear" SPOKEN (3.5s >= 3s since hazard, first clear since then)
        (14.0, False, "", 0),       # t=14.0 no obstacle      → NOT spoken (3s < 10s repeat limit)
        (21.0, False, "", 0),       # t=21.0 no obstacle      → SPOKEN (10s repeat limit since 11.0)
    ]

    results = []
    for t, detect, o_type, steps in sequence:
        count_before = len(system.spoken_messages)
        system.process_frame_state(t, detect, o_type, steps)
        spoken = len(system.spoken_messages) > count_before
        results.append((t, detect, o_type, steps, spoken))

    return results, system.clear_queue_calls

def print_results(mode, results, clear_calls):
    print(f"\n--- MODE: {mode.upper()} CODE ---")
    # Expected results for the refined sequence:
    expected = [True, True, True, False, True, False, True, False, True, False, True]
    all_passed = True
    print(f"{'Time':<6} | {'Action':<20} | {'Spoken':<7} | {'Expected':<8} | {'Status'}")
    print("-" * 65)
    for i, (t, detect, o_type, steps, spoken) in enumerate(results):
        status = "PASS" if spoken == expected[i] else "FAIL"
        if status == "FAIL": all_passed = False
        action = f"{o_type if detect else 'clear'} at {steps} steps"
        print(f"t={t:4.1f} | {action:20} | {str(spoken):7} | {str(expected[i]):8} | {status}")

    if mode == "new":
        preempt_pass = (5.0 in clear_calls) and (7.5 in clear_calls)
        print(f"\nUrgent pre-emption clear_tts_queue() called at t=5.0 & t=7.5: {'PASS' if preempt_pass else 'FAIL'}")
        if not preempt_pass: all_passed = False

    return all_passed

if __name__ == "__main__":
    results_new, clears_new = run_test_suite("new")
    new_passed = print_results("new", results_new, clears_new)

    results_old, clears_old = run_test_suite("old")
    old_passed = print_results("old", results_old, clears_old)

    print("\n" + "="*50)
    if new_passed and not old_passed:
        print("VERIFICATION SUCCESSFUL: Refined 'Path is clear' logic verified.")
    else:
        print("VERIFICATION FAILED")
        exit(1)
