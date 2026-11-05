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
# ANGLE TRACKING SETTINGS - TODO: CALIBRATION REQUIRED ON PHYSICAL CAMERA
# =============================================================================

# Home position timestamp when camera is initialized/centered
HOME_POSITION_TIMESTAMP = None

# Cumulative pan offset from home position (in arbitrary units, converted to angle)
CUMULATIVE_PAN_OFFSET_X = 0.0

# Angle limit in degrees from home center - DO NOT CHANGE DURING OPERATION
ANGLE_LIMIT_DEGREES = 34

# TODO: Calibrate these values based on actual camera-to-sensor distance
ESTIMATED_PAN_DISTANCE_FULL_SCREEN = 100  # Placeholder - measure on physical camera.

# TODO: This is an average pan velocity when tracking a stationary target
AVG_PAN_VELOCITY = 25.0  # Placeholder in arbitrary units per second

# Toggle this to enable/disable angle visualization overlay
DEBUG_ANGLE_TRACKING = True


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

# Device selection for model inference
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize XC Controller (replaces VISCA controller)
visca = CanonXCController(
    camera_ip=Settings.CAMERA_IP,
    port=Settings.XC_PORT,
    username=Settings.XC_USERNAME,
    password=Settings.XC_PASSWORD
)


# =============================================================================
# ANGLE TRACKING: FIXED-CENTER IMPLEMENTATION
# =============================================================================

def initialize_camera_fixed_center():
    """
    Initialize camera with fixed-center pan tracking.
    Sends stop command via XC protocol to center camera and records home timestamp.
    """
    print("[ANGLE TRACKING] Initializing camera at fixed center...")
    
    # Send XC stop command (stops current motor movement)
    visca.move(pan_direction=0x03, tilt_direction=0x03, pan_speed=0x00, tilt_speed=0x00)
    
    # Query position using XC Protocol info API
    try:
        encoder_values = visca.get_encoder_position()
        print(f"[XC PROTOCOL] Position query successful: {encoder_values}")
    except Exception as e:
        print(f"[FALLBACK] Using velocity estimation: {e}")
    
    # Record home timestamp and zero cumulative offset
    global HOME_POSITION_TIMESTAMP, CUMULATIVE_PAN_OFFSET_X
    
    if HOME_POSITION_TIMESTAMP is None:
        HOME_POSITION_TIMESTAMP = time.time()
    
    CUMULATIVE_PAN_OFFSET_X = 0.0
    
    # Log configuration summary
    print(f"[ANGLE TRACKING] Home position initialized at {time.strftime('%H:%M:%S')}")
    print(f"[ANGLE TRACKING] Angle limit: ±{ANGLE_LIMIT_DEGREES}° from center")
    print(f"[ANGLE TRACKING] Estimated pan distance full-screen: {ESTIMATED_PAN_DISTANCE_FULL_SCREEN}")
    print(f"[ANGLE TRACKING] Average pan velocity estimate: {AVG_PAN_VELOCITY}")


def calculate_current_angle(cumulative_offset, time_since_home):
    """Convert cumulative offset and elapsed time to estimated angle in degrees."""
    if HOME_POSITION_TIMESTAMP is None:
        return 0.0
    
    estimated_angle = (cumulative_offset / ESTIMATED_PAN_DISTANCE_FULL_SCREEN) * \
                      ANGLE_LIMIT_DEGREES * 2
    
    estimated_angle = max(-ANGLE_LIMIT_DEGREES, min(ANGLE_LIMIT_DEGREES, estimated_angle))
    return estimated_angle


def estimate_pan_velocity_and_distance():
    """Estimate current pan velocity and distance from home using accumulated tracking."""
    if HOME_POSITION_TIMESTAMP is None:
        time_since_home = 0.0
    else:
        time_since_home = time.time() - HOME_POSITION_TIMESTAMP
    
    if time_since_home > 0:
        estimated_distance = abs(CUMULATIVE_PAN_OFFSET_X) * (time_since_home / 1.0)
        estimated_velocity = CUMULATIVE_PAN_OFFSET_X / time_since_home if time_since_home > 0 else AVG_PAN_VELOCITY
    else:
        estimated_distance = 0.0
        estimated_velocity = AVG_PAN_VELOCITY
    
    return estimated_distance, estimated_velocity


# =============================================================================
# MODEL LOADING
# =============================================================================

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
last_frame_angle_debug = None

print("=" * 60)
print("Canon CR-N300 Auto-Tracking System (XC Protocol)")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print(f"Zone Threshold: ±{Settings.ZONE_X_THRESHOLD*100}% from center")
print(f"Switch Debounce: {Settings.SWITCH_DEBOUNCE_SECONDS}s")
print(f"Recovery Mode: Scan for {Settings.SCAN_DURATION_SECONDS}s each direction")

if not angle_tracking_initialized:
    initialize_camera_fixed_center()
    angle_tracking_initialized = True

print("=" * 60)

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
                
                estimated_new_position = CUMULATIVE_PAN_OFFSET_X + (error_x * Settings.MAX_PAN_SPEED / screen_center_x)
                ANGLE_THRESHOLD_PIXELS = (ESTIMATED_PAN_DISTANCE_FULL_SCREEN / 2)
                
                if estimated_new_position > ANGLE_THRESHOLD_PIXELS:
                    pan_speed = 0x00
                    print(f"[ENDSTOP] Right boundary hit! Position: {estimated_new_position:.1f} > {ANGLE_THRESHOLD_PIXELS}")
                else:
                    pan_speed = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 0x02)
                
                if estimated_new_position < -ANGLE_THRESHOLD_PIXELS:
                    pan_speed = 0x00
                    print(f"[ENDSTOP] Left boundary hit! Position: {estimated_new_position:.1f} < {-ANGLE_THRESHOLD_PIXELS}")
            else:
                pan_dir = 0x03
            
            if abs(error_y) > Settings.DEADBAND_Y:
                tilt_dir = 0x02 if error_y > 0 else 0x01
                tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 0x02)
            else:
                tilt_dir = 0x03
            
            visca.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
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
                x_delta = target_last_x - screen_center_x
                estimated_new_offset = CUMULATIVE_PAN_OFFSET_X + (x_delta * Settings.MAX_PAN_SPEED / screen_center_x)
                ANGLE_THRESHOLD_PIXELS = (ESTIMATED_PAN_DISTANCE_FULL_SCREEN / 2)
                
                if abs(estimated_new_offset) > ANGLE_THRESHOLD_PIXELS:
                    visca.move(0x03, 0x03, 0x00, 0x00)
                    print(f"[ENDSTOP ZONE] Blocked zone switch! Estimated position {estimated_new_offset:.1f} exceeds limit")
                else:
                    y_delta = screen_center_y - target_y
                    pan_speed = min(abs(x_delta) // 20, Settings.MAX_PAN_SPEED)
                    tilt_speed = abs(y_delta) // 15 if y_delta > 0 else 0x03
                    
                    pan_dir = 2 if x_delta > 0 else 1
                    tilt_dir = 2 if y_delta > 0 else 1
                    
                    visca.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                    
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
            visca.move(0x01, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        else:
            visca.move(0x02, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
    
    elif in_scan_mode:
        if target_lost_side < 0:
            visca.move(0x01, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        else:
            visca.move(0x02, 0x03, int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 0x03)
        
        time_since_target_lost = time.time() - scan_start_time
        if time_since_target_lost >= Settings.SCAN_DURATION_SECONDS:
            in_scan_mode = False
            target_lost_side *= -1
    else:
        visca.stop()
    
    if not target_found and not in_scan_mode:
        visca.stop()
    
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
    
    if DEBUG_ANGLE_TRACKING and angle_tracking_initialized:
        time_since_home = time.time() - HOME_POSITION_TIMESTAMP
        current_angle = calculate_current_angle(CUMULATIVE_PAN_OFFSET_X, time_since_home)
        
        if last_frame_angle_debug is not None and abs(current_angle - last_frame_angle_debug) < 0.1:
            pass
        else:
            last_frame_angle_debug = current_angle
            
            boundary_fraction = ANGLE_LIMIT_DEGREES / 2
            boundary_pixel_x = int(width * boundary_fraction / ANGLE_LIMIT_DEGREES)
            
            cv2.line(annotated_frame,
                     (boundary_pixel_x, 0),
                     (boundary_pixel_x, height),
                     (0, 165, 255), 3)
            
            cv2.line(annotated_frame,
                     (width - boundary_pixel_x, 0),
                     (width - boundary_pixel_x, height),
                     (0, 165, 255), 3)
            
            warning_fraction = (ANGLE_LIMIT_DEGREES * 0.9) / ANGLE_LIMIT_DEGREES
            warning_pixel_x = int(width * warning_fraction / ANGLE_LIMIT_DEGREES)
            
            cv2.line(annotated_frame,
                     (warning_pixel_x, 0),
                     (warning_pixel_x, height),
                     (255, 165, 0), 2)
            
            cv2.putText(annotated_frame, f"PAN: {current_angle:+.1f}°", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"LIM: ±{ANGLE_LIMIT_DEGREES}°", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            if abs(current_angle) > ANGLE_LIMIT_DEGREES * 0.9:
                warning_text = f"WARNING: {int(100 - (abs(current_angle)/ANGLE_LIMIT_DEGREES*100))}%"
                cv2.putText(annotated_frame, warning_text, (10, height-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("Canon CR-N300 Auto-Tracking", annotated_frame)
    
    if frame_count % 5 == 0:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            visca.stop()
            print("\nExiting...")
            break

stream.stop()
cv2.destroyAllWindows()