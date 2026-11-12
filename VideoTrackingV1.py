"""
VideoTrackingV1.py
===================
Auto-tracking system using local video file for testing without camera hardware.

This script tests the encoder-based tracking logic with a local video file.
Uses MockXCProtocolController to simulate camera behavior.
No physical camera or network required.

Requirements:
- Local video file (MP4, AVI, MKV, etc.)
- YOLO model for object detection
- Optional: MockXCProtocolController module for simulated camera control
"""

import time
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path

# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

class Settings:
    """Centralized configuration for video, tracking, and model settings."""
    
    # 1. Video File Setup (REQUIRED - must point to local video file)
    VIDEO_FILE_PATH = "C:/Users/sethv/Documents/Tracking Test Folder/Gym-Tracking-Code/Tracking Test Video.mp4"
    
    # XC Protocol Settings (used for mock controller simulation)
    CAMERA_IP = "192.168.2.163"  # Dummy IP for logging
    
    # 2. Tracking Deadband & Speed Settings (pixels from center before movement)
    DEADBAND_X = 60   # Left/right tolerance before movement
    DEADBAND_Y = 50   # Up/down tolerance
    
    # 3. Speed Control (XC protocol speed range is typically 1 to 16)
    MAX_PAN_SPEED = 12    # Pan motor max speed
    MAX_TILT_SPEED = 10   # Tilt motor max speed
    
    # 4. Object Detection Settings
    TARGET_CLASS_NAME = "action"  # Replace with your target class name
    
    # Zone-based tracking settings
    ZONE_X_THRESHOLD = 0.30  # ±30% of screen width for switching zones
    SWITCH_DEBOUNCE_SECONDS = 0.5  # Wait before switching zones
    
    # Target loss recovery settings
    SCAN_DURATION_SECONDS = 2.0  # How long to scan in each direction
    SCAN_SPEED_MULTIPLIER = 1.5  # Scan faster than normal tracking


# =============================================================================
# ENCODER TRACKING SETTINGS - HARDCODED VALUES (NO CALIBRATION NEEDED)
# =============================================================================

# Hardcoded encoder values from camera specification
CENTER_ENCODER = -38          # Encoder value at center position
LEFT_ENDSTOP = -3819          # Left endstop encoder value
RIGHT_ENDSTOP = 3819          # Right endstop encoder value

# Safe limit is 100% of full range (allows camera to reach actual endstops)
SAFE_LIMIT_STEPS = 3819       # Maximum encoder delta from center in steps

# Toggle debug visualization overlay for encoder positions
DEBUG_ENCODER_TRACKING = True

# Controller mode: "mock" uses simulated controller for testing without camera
CONTROLLER_MODE = "mock"

# Enable/Disable model inference (set to False to test without AI detection)
ENABLE_MODEL_INFERENCE = True


# =============================================================================
# MOCK XC PROTOCOL CONTROLLER IMPORT
# =============================================================================

try:
    from MockXCProtocolController import MockXCProtocolController
    MOCK_CONTROLLER_AVAILABLE = True
except ImportError:
    MOCK_CONTROLLER_AVAILABLE = False
    print("[NOTE] MockXCProtocolController not found. Using dummy controller for video testing.")


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

# Device selection for model inference
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize mock controller (no real camera needed)
if CONTROLLER_MODE == "mock" and MOCK_CONTROLLER_AVAILABLE:
    print(f"[CONTROLLER] Using mock controller mode (CONTROLLER_MODE={CONTROLLER_MODE})")
    xc_controller = MockXCProtocolController(
        camera_ip=Settings.CAMERA_IP,
        center_encoder=CENTER_ENCODER,
        left_endstop=LEFT_ENDSTOP,
        right_endstop=RIGHT_ENDSTOP
    )
else:
    print(f"[CONTROLLER] Using mock controller (CONTROLLER_MODE={CONTROLLER_MODE})")
    # Dummy controller that tracks simulated encoder positions
    class DummyXCProtocolController:
        def __init__(self, camera_ip, center_encoder=-38, left_endstop=-3819, right_endstop=3819):
            self.camera_ip = camera_ip
            self.center_encoder = center_encoder
            self.left_endstop = left_endstop
            self.right_endstop = right_endstop
            self.current_pan_encoder = center_encoder
            self.command_log = []
        
        def move(self, pan_dir, tilt_dir, pan_speed=12, tilt_speed=10):
            timestamp = time.time()
            command = f"[{timestamp:.3f}] MOVE: pan={pan_dir}, tilt={tilt_dir}, speed={pan_speed}/{tilt_speed}"
            self.command_log.append(command)
            print(f"    {command}")
            
            # Simulate encoder movement
            if pan_dir in (1, 2):  # Moving, not stopping
                time_step = max(0.05, timestamp - (self.command_log[-2]['timestamp'] if len(self.command_log) > 1 else timestamp))
                movement_amount = int(time_step * pan_speed * 100)
                
                if pan_dir == 1:  # Left
                    self.current_pan_encoder -= movement_amount
                elif pan_dir == 2:  # Right
                    self.current_pan_encoder += movement_amount
            
            # Clip to prevent going beyond endstops
            max_pan_range = abs(self.left_endstop - self.center_encoder) * 0.95
            if self.current_pan_encoder < self.center_encoder - max_pan_range:
                self.current_pan_encoder = int(self.center_encoder - max_pan_range)
            elif self.current_pan_encoder > self.center_encoder + max_pan_range:
                self.current_pan_encoder = int(self.center_encoder + max_pan_range)
        
        def stop(self):
            command = f"[{time.time():.3f}] STOP"
            self.command_log.append(command)
            print(f"    {command}")
        
        def get_encoder_position(self):
            return {
                'pan': self.current_pan_encoder,
                'tilt': 0,
                'zoom': 0
            }
    
    xc_controller = DummyXCProtocolController(
        camera_ip=Settings.CAMERA_IP,
        center_encoder=CENTER_ENCODER,
        left_endstop=LEFT_ENDSTOP,
        right_endstop=RIGHT_ENDSTOP
    )

# Initialize encoder tracking state (simulated - no real camera)
print(f"[ENCODER TRACKING] Simulating encoder initialization...")
print(f"[ENCODER TRACKING] Center encoder value: {CENTER_ENCODER}")
print(f"[ENCODER TRACKING] Left endstop: {LEFT_ENDSTOP} (delta: {LEFT_ENDSTOP - CENTER_ENCODER:+d} steps)")
print(f"[ENCODER TRACKING] Right endstop: {RIGHT_ENDSTOP} (delta: {RIGHT_ENDSTOP - CENTER_ENCODER:+d} steps)")
print(f"[ENCODER TRACKING] Safe limit: ±{SAFE_LIMIT_STEPS} encoder steps from center")
print(f"[ENCODER TRACKING] Full range utilization enabled (100% to endstops)")

# Load YOLO model
def load_model(model_path):
    """Load YOLO model with error handling."""
    try:
        return YOLO(str(model_path))
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        exit()


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    SCRIPT_DIR / "Setv9_v5_E300_ActionBallUpWeightP55.pt"
)
print(f"Loading model from: {MODEL_PATH}")
model = load_model(MODEL_PATH)

# Open video file
cap = cv2.VideoCapture(Settings.VIDEO_FILE_PATH)

if not cap.isOpened():
    raise Exception(f"Could not open video file: {Settings.VIDEO_FILE_PATH}")

# Get frame dimensions
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("=" * 60)
print("Video Tracking System (Local File - Mock Controller)")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print(f"Zone Threshold: ±{Settings.ZONE_X_THRESHOLD*100}% from center")
print(f"Switch Debounce: {Settings.SWITCH_DEBOUNCE_SECONDS}s")
print(f"Recovery Mode: Scan for {Settings.SCAN_DURATION_SECONDS}s each direction")
print(f"Encoder Limits: Center={CENTER_ENCODER}, Left={LEFT_ENDSTOP}, Right={RIGHT_ENDSTOP}")
print(f"Safe Range: ±{SAFE_LIMIT_STEPS} steps from center (100%)")
print(f"Video Source: {Settings.VIDEO_FILE_PATH}")


# =============================================================================
# MAIN EXECUTION LOOP
# =============================================================================

frame_count = 0
latest_result = None
target_class_lower = Settings.TARGET_CLASS_NAME.lower()

current_zone = "center"
last_switch_time = 0
target_last_x = width // 2
target_lost_side = 0

in_scan_mode = False
scan_start_time = 0

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        break
    
    frame_count += 1
    
    # Run model inference every 2 frames
    if frame_count % 2 == 0:
        results = model(frame, device=device, verbose=False)
        latest_result = results[0]
    
    target_found = False
    annotated_frame = frame.copy()
    
    if latest_result is not None:
        annotated_frame = latest_result.plot(img=annotated_frame)
        
        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            if class_name != target_class_lower:
                continue
            
            target_found = True
            
            coords = box.xyxy[0]
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            target_x, target_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            cv2.circle(annotated_frame, (target_x, target_y), 8, (0, 0, 255), -1)
            cv2.line(annotated_frame, (width // 2, height // 2),
                     (target_x, target_y), (0, 255, 255), 2)
            
            error_x = target_x - width // 2
            error_y = target_y - height // 2
            
            pan_dir = 0x03
            tilt_dir = 0x03
            pan_speed = 0
            tilt_speed = 0
            
            if abs(error_x) > Settings.DEADBAND_X:
                pan_dir = 2 if error_x > 0 else 1
                pan_ratio = min(abs(error_x) / (width // 2), 1.0)
                
                # Query current encoder position and calculate delta from center
                current_encoder = xc_controller.get_encoder_position()["pan"]
                encoder_delta = current_encoder - CENTER_ENCODER
                
                # Calculate projected new position if movement occurs
                pan_speed_val = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 2)
                
                # Projected encoder delta (simple linear estimation)
                projected_delta = encoder_delta + (encoder_delta / abs(encoder_delta) if encoder_delta != 0 else 1) * pan_speed_val
                
                # Check right boundary (positive delta)
                if projected_delta > SAFE_LIMIT_STEPS:
                    pan_speed_val = 0
                    print(f"[ENDSTOP] Right boundary hit! Encoder delta: {projected_delta:+d} > {SAFE_LIMIT_STEPS}")
                else:
                    pan_speed = pan_speed_val
                
                # Check left boundary (negative delta)
                if projected_delta < -SAFE_LIMIT_STEPS:
                    pan_speed = 0
                    print(f"[ENDSTOP] Left boundary hit! Encoder delta: {projected_delta:+d} < {-SAFE_LIMIT_STEPS}")
            else:
                pan_dir = 3
                
            if abs(error_y) > Settings.DEADBAND_Y:
                tilt_dir = 2 if error_y > 0 else 1
                tilt_ratio = min(abs(error_y) / (height // 2), 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 2)
            else:
                tilt_dir = 3
                
            xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
    
    if target_found:
        if error_x > (width // 2) * Settings.ZONE_X_THRESHOLD:
            target_zone = "right"
        elif error_x < -(width // 2) * Settings.ZONE_X_THRESHOLD:
            target_zone = "left"
        else:
            target_zone = "center"
        
        if current_zone != target_zone:
            time_elapsed = time.time() - last_switch_time
            if time_elapsed >= Settings.SWITCH_DEBOUNCE_SECONDS:
                # Query current encoder position for boundary check
                current_encoder = xc_controller.get_encoder_position()["pan"]
                encoder_delta = current_encoder - CENTER_ENCODER
                
                # Calculate movement impact on encoder position
                x_delta = target_last_x - (width // 2)
                max_encoder_delta = abs(encoder_delta) * 0.02  # Rough estimate of movement per frame
                
                projected_new_delta = encoder_delta + (x_delta / abs(x_delta) if x_delta != 0 else 1) * max_encoder_delta
                
                if abs(projected_new_delta) > SAFE_LIMIT_STEPS:
                    xc_controller.move(3, 3, 0, 3)  # Stop pan, continue tilt
                    print(f"[ENDSTOP ZONE] Blocked zone switch! Encoder delta {encoder_delta:+d} would exceed ±{SAFE_LIMIT_STEPS}")
                else:
                    y_delta = (height // 2) - target_y
                    pan_speed = min(abs(x_delta) // 20, Settings.MAX_PAN_SPEED)
                    tilt_speed = abs(y_delta) // 15 if y_delta > 0 else 3
                    
                    pan_dir = 2 if x_delta > 0 else 1
                    tilt_dir = 2 if y_delta > 0 else 1
                    
                    xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                    
                    current_zone = target_zone
                    last_switch_time = time.time()
                    target_lost_side = 0
    
    elif not in_scan_mode:
        in_scan_mode = True
        scan_start_time = time.time()
        
        if target_lost_side == 0 or target_last_x < (width // 2):
            target_lost_side = -1
        else:
            target_lost_side = 1
        
        if target_lost_side < 0:
            xc_controller.move(1, 3, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 3)
        else:
            xc_controller.move(2, 3, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 3)
    
    elif in_scan_mode:
        if target_lost_side < 0:
            xc_controller.move(1, 3, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 3)
        else:
            xc_controller.move(2, 3, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 3)
        
        time_since_target_lost = time.time() - scan_start_time
        if time_since_target_lost >= Settings.SCAN_DURATION_SECONDS:
            in_scan_mode = False
            target_lost_side *= -1
    else:
        xc_controller.move(3, 3, 0, 3)
    
    if not target_found and not in_scan_mode:
        xc_controller.move(3, 3, 0, 3)
    
    # Draw debug overlays
    cv2.rectangle(annotated_frame,
                  (width // 2 - Settings.DEADBAND_X, height // 2 - Settings.DEADBAND_Y),
                  (width // 2 + Settings.DEADBAND_X, height // 2 + Settings.DEADBAND_Y),
                  (255, 255, 0), 1)
    cv2.drawMarker(annotated_frame, (width // 2, height // 2),
                   (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
    
    zone_x = int((width // 2) * Settings.ZONE_X_THRESHOLD)
    cv2.line(annotated_frame, 
             (int(width // 2 - zone_x), 0), 
             (int(width // 2 - zone_x), height), 
             (0, 255, 0), 2)
    cv2.line(annotated_frame, 
             (int(width // 2 + zone_x), 0), 
             (int(width // 2 + zone_x), height), 
             (0, 255, 0), 2)
    
    if in_scan_mode:
        time_remaining = int(Settings.SCAN_DURATION_SECONDS - (time.time() - scan_start_time))
        cv2.putText(annotated_frame, f"SCAN MODE: {time_remaining}s", (10, height-30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    if DEBUG_ENCODER_TRACKING and xc_controller.get_encoder_position()["pan"] is not None:
        # Query current encoder position
        current_encoder = xc_controller.get_encoder_position()["pan"]
        encoder_delta = current_encoder - CENTER_ENCODER
        
        boundary_steps = SAFE_LIMIT_STEPS
        warning_steps = int(boundary_steps * 0.95)  # 95% warning threshold
        
        # Display encoder-based debug info at top-left
        cv2.putText(annotated_frame, f"ENC: {current_encoder:+d}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"DELTA: {encoder_delta:+d} steps", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"LIM: ±{SAFE_LIMIT_STEPS} steps", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Draw encoder-based warning line at 95% threshold
        if abs(encoder_delta) > warning_steps:
            warning_text = f"WARNING: {int(100 - (abs(encoder_delta)/SAFE_LIMIT_STEPS*100))}%"
            cv2.putText(annotated_frame, warning_text, (10, height-30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("Video Tracking (Local File)", annotated_frame)
    
    # Exit on 'q' key or end of video
    if frame_count % 5 == 0:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            xc_controller.stop()
            print("\nExiting...")
            break
    
    # Also exit if video ends
    if frame_count >= int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
        xc_controller.stop()
        print("Video ended.")
        break


# Release resources
cap.release()
cv2.destroyAllWindows()
