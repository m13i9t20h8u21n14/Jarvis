import time
import threading

class HapticFeedback:
    def __init__(self):
        self.enabled = False
        try:
            # Stub for Raspberry Pi GPIO library
            import RPi.GPIO as GPIO
            self.GPIO = GPIO
            self.enabled = True
            
            # Setup BCM pin numbering
            self.GPIO.setmode(self.GPIO.BCM)
            
            # Define pins for Left and Right vibration motors
            self.LEFT_MOTOR_PIN = 17
            self.RIGHT_MOTOR_PIN = 27
            
            self.GPIO.setup(self.LEFT_MOTOR_PIN, self.GPIO.OUT)
            self.GPIO.setup(self.RIGHT_MOTOR_PIN, self.GPIO.OUT)
            
            # Ensure they are off initially
            self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.LOW)
            self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.LOW)
            print("Haptic Feedback Engine Initialized.")
        except ImportError:
            # We are not running on a Raspberry Pi (e.g. testing on Windows laptop)
            self.enabled = False
            print("Warning: RPi.GPIO not found. Running Haptics in Stub Mode.")

    def trigger_left(self, duration=0.5):
        threading.Thread(target=self._buzz_left, args=(duration,), daemon=True).start()
        
    def _buzz_left(self, duration):
        if self.enabled:
            self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.HIGH)
            time.sleep(duration)
            self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.LOW)
        else:
            print(f"[HAPTIC SIMULATION]: Buzzing LEFT motor for {duration}s")

    def trigger_right(self, duration=0.5):
        threading.Thread(target=self._buzz_right, args=(duration,), daemon=True).start()

    def _buzz_right(self, duration):
        if self.enabled:
            self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.HIGH)
            time.sleep(duration)
            self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.LOW)
        else:
            print(f"[HAPTIC SIMULATION]: Buzzing RIGHT motor for {duration}s")
            
    def trigger_both(self, duration=1.0):
        threading.Thread(target=self._buzz_both, args=(duration,), daemon=True).start()

    def trigger_double_both(self, pulse_s=0.18, gap_s=0.14):
        """Play a distinct double haptic pulse on both motors (e.g. camera health warning)."""
        threading.Thread(target=self._buzz_double_both, args=(pulse_s, gap_s), daemon=True).start()

    def _buzz_double_both(self, pulse_s, gap_s):
        if self.enabled:
            for idx in range(2):
                self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.HIGH)
                self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.HIGH)
                time.sleep(pulse_s)
                self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.LOW)
                self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.LOW)
                if idx == 0:
                    time.sleep(gap_s)
        else:
            print(f"[HAPTIC SIMULATION]: Double-buzzing BOTH motors ({pulse_s}s x2, gap {gap_s}s) (CAMERA HEALTH ALERT)")
        
    def _buzz_both(self, duration):
        if self.enabled:
            self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.HIGH)
            self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.HIGH)
            time.sleep(duration)
            self.GPIO.output(self.LEFT_MOTOR_PIN, self.GPIO.LOW)
            self.GPIO.output(self.RIGHT_MOTOR_PIN, self.GPIO.LOW)
        else:
            print(f"[HAPTIC SIMULATION]: Buzzing BOTH motors for {duration}s (CRITICAL WARNING)")

    def cleanup(self):
        if self.enabled:
            self.GPIO.cleanup()
