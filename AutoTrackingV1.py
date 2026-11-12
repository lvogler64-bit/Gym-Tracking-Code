"""
AutoTrackingV1.py
==================
Canon CR-N300 Auto-Tracking System using XC Protocol with encoder-based tracking.

This script controls a Canon PTZ camera via HTTP XC Protocol for live RTSP streams.
Uses hardcoded encoder values (-38 center, -3819 left, +3819 right) for 100% range utilization.

Requirements:
- Canon CR-N300 or compatible PTZ camera with XC Protocol support
- Camera IP on local network (default: 192.168.2.163)
- XC Protocol enabled on camera (HTTP port default: 80)
- YOLO model for object detection
"""

import threading
import time
import urllib.request
import urllib.parse
import urllib.error
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path

# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

class Settings:
    """Centralized configuration for camera, tracking, and model settings."""
    
    # 1. Camera & Network Setup
    CAMERA_IP = "192.168.2.163"
    RTSP_URL = "rtsp://admin:yourpassword@192.168.2.163/rtpstream/config1"
    
    # XC Protocol Settings
    XC_PORT = 80          # Default HTTP port (use 443 for HTTPS)
    XC_USERNAME = None    # Set to camera username if authentication is enabled
    XC_PASSWORD = None    # Set to camera password if authentication is enabled
    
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
# CANON XC PROTOCOL CONTROLLER
# =============================================================================

class CanonXCController:
    """
    HTTP Controller for Canon PTZ cameras using the Canon XC Protocol.
    Replaces VISCA-over-IP socket communication with non-blocking REST requests.
    """
    def __init__(self, camera_ip: str, port: int = 80, username: str = None, password: str = None):
        self.camera_ip = camera_ip
        self.port = port
        self.username = username
        self.password = password
        self.last_cmd = None
        self._lock = threading.Lock()

        # Configure HTTP Authentication if credentials are provided
        if self.username and self.password:
            base_url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/"
            password_mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            password_mgr.add_password(None, base_url, self.username, self.password)
            handler = urllib.request.HTTPDigestAuthHandler(password_mgr)
            opener = urllib.request.build_opener(handler)
            urllib.request.install_opener(opener)

    def _send_request(self, params: dict):
        query = urllib.parse.urlencode(params)
        url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/control.cgi?{query}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Python-XC-Client"})
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                pass
        except Exception as e:
            print(f"[XC ERROR] HTTP request failed: {e}")

    def _send_async(self, params: dict):
        """Dispatches command in a background thread and ignores duplicate commands."""
        cmd_tuple = tuple(sorted(params.items()))
        with self._lock:
            if cmd_tuple == self.last_cmd:
                return  # Skip redundant HTTP request if movement parameters haven't changed
            self.last_cmd = cmd_tuple

        threading.Thread(target=self._send_request, args=(params,), daemon=True).start()

    def move(self, pan_direction: int, tilt_direction: int, pan_speed: int, tilt_speed: int):
        """
        Translates directional pan/tilt inputs into Canon XC HTTP drive commands.
        
        Directions:
            1 or 0x01: Left / Up
            2 or 0x02: Right / Down
            3 or 0x03: Stop
        """
        params = {}

        # Pan Direction & Speed
        if pan_direction in (1, 0x01):
            params["pan"] = "left"
            params["pan.speed"] = max(1, min(int(pan_speed), 16))
        elif pan_direction in (2, 0x02):
            params["pan"] = "right"
            params["pan.speed"] = max(1, min(int(pan_speed), 16))
        else:
            params["pan"] = "stop"

        # Tilt Direction & Speed
        if tilt_direction in (1, 0x01):
            params["tilt"] = "up"
            params["tilt.speed"] = max(1, min(int(tilt_speed), 16))
        elif tilt_direction in (2, 0x02):
            params["tilt"] = "down"
            params["tilt.speed"] = max(1, min(int(tilt_speed), 16))
        else:
            params["tilt"] = "stop"

        self._send_async(params)

    def stop(self):
        """Sends immediate stop command for both Pan and Tilt."""
        self._send_async({"pan": "stop", "tilt": "stop"})

    def get_encoder_position(self) -> dict:
        """Queries the camera position metadata from info.cgi endpoint."""
        url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/info.cgi"
        req = urllib.request.Request(url, headers={"User-Agent": "Python-XC-Client"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            body = resp.read().decode("utf-8")
            data = {}
            for line in body.splitlines():
                if "=" in line:
                    k, v = line.replace(":=", "=").split("=", 1)
                    data[k.strip()] = v.strip()
            return {
                "pan": int(data.get("c.1.pan", 0)),
                "tilt": int(data.get("c.1.tilt", 0)),
                "zoom": int(data.get("c.1.zoom", 0))
            }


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

# Controller mode: "real" uses XC Protocol over HTTP
CONTROLLER_MODE = "real"

# Enable/Disable model inference (set to False to test without AI detection)
ENABLE_MODEL_INFERENCE = True


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

# Device selection for model inference
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize controller (XC Protocol over HTTP for Canon CR-N300)
print(f"[CONTROLLER] Using real XC Protocol controller (CONTROLLER_MODE={CONTROLLER_MODE})")
xc_controller = CanonXCController(
    camera_ip=Settings.CAMERA_IP,
    port=Settings.XC_PORT,
    username=Settings.XC_USERNAME,
    password=Settings.XC_PASSWORD
)

# Initialize camera with encoder-based pan tracking
def initialize_camera_fixed_center():
    """
    Initialize camera with encoder-based pan tracking.
    Sends stop command via XC protocol, queries actual encoder position, and logs configuration.
    """
    print("[ENCODER TRACKING] Initializing camera at fixed center...")
    
    # Send XC stop command (stops current motor movement)
    xc_controller.move(pan_direction=0x03, tilt_direction=0x03, pan_speed=0x00, tilt_speed=0x00)
    
    # Query actual encoder position from camera
    try:
        encoder_values = xc_controller.get_encoder_position()
        current_pan = encoder_values["pan"]
        print(f"[ENCODER TRACKING] Current encoder position: pan={current_pan}, tilt={encoder_values['tilt']}, zoom={encoder_values['zoom']}")
        
        # Log actual center encoder value for reference
        print(f"[ENCODER TRACKING] Center encoder value: {CENTER_ENCODER}")
        print(f"[ENCODER TRACKING] Left endstop: {LEFT_ENDSTOP} (delta: {LEFT_ENDSTOP - CENTER_ENCODER:+d} steps)")
        print(f"[ENCODER TRACKING] Right endstop: {RIGHT_ENDSTOP} (delta: {RIGHT_ENDSTOP - CENTER_ENCODER:+d} steps)")
    except Exception as e:
        print(f"[FALLBACK] Encoder query failed, using default values: {e}")
        current_pan = CENTER_ENCODER
    
    # Log configuration summary
    print(f"[ENCODER TRACKING] Safe limit: ±{SAFE_LIMIT_STEPS} encoder steps from center")
    print(f"[ENCODER TRACKING] Full range utilization enabled (100% to endstops)")

initialize_camera_fixed_center()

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


# =============================================================================
# THREADED CAMERA STREAM (Low-Latency RTSP)
# =============================================================================

class ThreadedRTSPStream:
    """Background thread for continuous RTSP frame capture (zero-copy)."""
    
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, -1)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, -1)
        
        self.status, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        self._frame_ready = threading.Event()
        
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()
    
    def update(self):
        while not self.stopped:
            if not self.cap.isOpened():
                break
            status, frame = self.cap.read()
            if status and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.status = status
                self._frame_ready.set()
            else:
                self._frame_ready.clear()
    
    def read(self, wait=False):
        if wait and self._frame_ready.wait(timeout=0.1):
            with self.lock:
                return self.status, self.frame
        return self.read_no_wait()
    
    def read_no_wait(self):
        with self.lock:
            if self.frame is not None:
                return self.status, self.frame.copy()
            return self.status, None
    
    def stop(self):
        self.stopped = True
        self._frame_ready.clear()
        self.cap.release()


# =============================================================================
# MAIN EXECUTION LOOP
# =============================================================================

stream = ThreadedRTSPStream(Settings.RTSP_URL)

time.sleep(0.5)
ret, initial_frame = stream.read_no_wait()
if initial_frame is None:
    print("Error: Unable to connect to RTSP stream.")
    exit()

height, width, _ = initial_frame.shape
screen_center_x = width // 2
screen_center_y = height // 2

frame_count = 0
latest_result = None
target_class_lower = Settings.TARGET_CLASS_NAME.lower()

current_zone = "center"
last_switch_time = 0
target_last_x = screen_center_x
target_lost_side = 0

in_scan_mode = False
scan_start_time = 0

angle_tracking_initialized = False
encoder_position_cache = {}  # Cache last encoder reading for delta calculation

print("=" * 60)
print("Canon CR-N300 Auto-Tracking System (XC Protocol - Encoder Based)")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print(f"Zone Threshold: ±{Settings.ZONE_X_THRESHOLD*100}% from center")
print(f"Switch Debounce: {Settings.SWITCH_DEBOUNCE_SECONDS}s")
print(f"Recovery Mode: Scan for {Settings.SCAN_DURATION_SECONDS}s each direction")
print(f"Encoder Limits: Center={CENTER_ENCODER}, Left={LEFT_ENDSTOP}, Right={RIGHT_ENDSTOP}")
print(f"Safe Range: ±{SAFE_LIMIT_STEPS} steps from center (100%)")

if not angle_tracking_initialized:
    initialize_camera_fixed_center()
    angle_tracking_initialized = True
    encoder_position_cache = xc_controller.get_encoder_position()  # Cache initial position

while True:
    ret, frame = stream.read(wait=True)
    if not ret or frame is None:
        continue
    
    frame_count += 1
    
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
            cv2.line(annotated_frame, (screen_center_x, screen_center_y),
                     (target_x, target_y), (0, 255, 255), 2)
            
            error_x = target_x - screen_center_x
            error_y = target_y - screen_center_y
            
            if abs(error_x) > Settings.DEADBAND_X:
                pan_dir = 0x02 if error_x > 0 else 0x01
                pan_ratio = min(abs(error_x) / screen_center_x, 1.0)
                
                # Query current encoder position and calculate delta from center
                current_encoder = xc_controller.get_encoder_position()["pan"]
                encoder_delta = current_encoder - CENTER_ENCODER
                
                # Calculate projected new position if movement occurs
                pan_speed_val = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 0x02)
                
                # Projected encoder delta (simple linear estimation)
                projected_delta = encoder_delta + (encoder_delta / abs(encoder_delta) if encoder_delta != 0 else 1) * pan_speed_val
                
                # Check right boundary (positive delta)
                if projected_delta > SAFE_LIMIT_STEPS:
                    pan_speed_val = 0x00
                    print(f"[ENDSTOP] Right boundary hit! Encoder delta: {projected_delta:+d} > {SAFE_LIMIT_STEPS}")
                else:
                    pan_speed = pan_speed_val
                
                # Check left boundary (negative delta)
                if projected_delta < -SAFE_LIMIT_STEPS:
                    pan_speed = 0x00
                    print(f"[ENDSTOP] Left boundary hit! Encoder delta: {projected_delta:+d} < {-SAFE_LIMIT_STEPS}")
            else:
                pan_dir = 0x03
                
            if abs(error_y) > Settings.DEADBAND_Y:
                tilt_dir = 0x02 if error_y > 0 else 0x01
                tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 0x02)
            else:
                tilt_dir = 0x03
                
            xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
            break
    
    if target_found:
        if error_x > screen_center_x * Settings.ZONE_X_THRESHOLD:
            target_zone = "right"
        elif error_x < -screen_center_x * Settings.ZONE_X_THRESHOLD:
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
                x_delta = target_last_x - screen_center_x
                max_encoder_delta = abs(encoder_delta) * 0.02  # Rough estimate of movement per frame
                
                projected_new_delta = encoder_delta + (x_delta / abs(x_delta) if x_delta != 0 else 1) * max_encoder_delta
                
                if abs(projected_new_delta) > SAFE_LIMIT_STEPS:
                    xc_controller.move(0x03, 0x03, 0x00, 0x03)  # Stop pan, continue tilt
                    print(f"[ENDSTOP ZONE] Blocked zone switch! Encoder delta {encoder_delta:+d} would exceed ±{SAFE_LIMIT_STEPS}")
                else:
                    y_delta = screen_center_y - target_y
                    pan_speed = min(abs(x_delta) // 20, Settings.MAX_PAN_SPEED)
                    tilt_speed = abs(y_delta) // 15 if y_delta > 0 else 0x03
                    
                    pan_dir = 2 if x_delta > 0 else 1
                    tilt_dir = 2 if y_delta > 0 else 1
                    
                    xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                    
                    current_zone = target_zone
                    last_switch_time = time.time()
                    target_lost_side = 0
    
    elif not in_scan_mode:
        in_scan_mode = True
        scan_start_time = time.time()
        
        if target_lost_side == 0 or target_last_x < screen_center_x:
            target_lost_side = -1
        else:
            target_lost_side = 1
        
        if target_lost_side < 0:
            xc_controller.move(0x01, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        else:
            xc_controller.move(0x02, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
    
    elif in_scan_mode:
        if target_lost_side < 0:
            xc_controller.move(0x01, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        else:
            xc_controller.move(0x02, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        
        time_since_target_lost = time.time() - scan_start_time
        if time_since_target_lost >= Settings.SCAN_DURATION_SECONDS:
            in_scan_mode = False
            target_lost_side *= -1
    else:
        xc_controller.move(0x03, 0x03, 0x00, 0x03)
    
    if not target_found and not in_scan_mode:
        xc_controller.move(0x03, 0x03, 0x00, 0x03)
    
    cv2.rectangle(annotated_frame,
                  (screen_center_x - Settings.DEADBAND_X, screen_center_y - Settings.DEADBAND_Y),
                  (screen_center_x + Settings.DEADBAND_X, screen_center_y + Settings.DEADBAND_Y),
                  (255, 255, 0), 1)
    cv2.drawMarker(annotated_frame, (screen_center_x, screen_center_y),
                   (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
    
    zone_x = int(screen_center_x * Settings.ZONE_X_THRESHOLD)
    cv2.line(annotated_frame, 
             (int(screen_center_x - zone_x), 0), 
             (int(screen_center_x - zone_x), height), 
             (0, 255, 0), 2)
    cv2.line(annotated_frame, 
             (int(screen_center_x + zone_x), 0), 
             (int(screen_center_x + zone_x), height), 
             (0, 255, 0), 2)
    
    if in_scan_mode:
         time_remaining = int(Settings.SCAN_DURATION_SECONDS - (time.time() - scan_start_time))
         cv2.putText(annotated_frame, f"SCAN MODE: {time_remaining}s", (10, height-30), 
                     cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    if DEBUG_ENCODER_TRACKING and angle_tracking_initialized:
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
    
    cv2.imshow("Canon CR-N300 Auto-Tracking", annotated_frame)
    
    if frame_count % 5 == 0:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            xc_controller.stop()
            stream.stop()
            print("\nExiting...")
            break

# Release resources
stream.stop()
cv2.destroyAllWindows()
