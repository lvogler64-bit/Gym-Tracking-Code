import threading
import time
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path
from Camera_Control_Settings import CanonVISCAEncoderController


# =============================================================================
# CAMERA INPUT CONFIGURATION
# =============================================================================
# Choose input source: "rtsp://admin:password@192.168.2.163/rtpstream/config1" for live camera
# or provide a local video file path (e.g., "Tracking Test Video.mp4")
# Set to None/empty string to force RTSP stream mode
CAMERA_INPUT_SOURCE = "Tracking Test Video.mp4"  # VIDEO MODE - Set to your test video filename

# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

class Settings:
    """Centralized configuration for camera, tracking, and model settings."""
    
    # 1. Camera & Network Setup (dynamic based on input source)
    CAMERA_IP = "192.168.2.163"
    
    # Use video file if specified, otherwise use RTSP URL
    if str(CAMERA_INPUT_SOURCE).lower().endswith(('.mp4', '.avi', '.mkv', '.mov')):
        VIDEO_FILE_PATH = str(CAMERA_INPUT_SOURCE)
        RTSP_URL = None
    else:
        VIDEO_FILE_PATH = None
        RTSP_URL = "rtsp://admin:yourpassword@192.168.2.163/rtpstream/config1"
    
    # 2. Tracking Deadband & Speed Settings (pixels from center before movement)
    DEADBAND_X = 60   # Left/right tolerance before movement
    DEADBAND_Y = 50   # Up/down tolerance
    
    # 3. VISCA Speed Control (hex values: 0x01=slow, 0x18=fast)
    MAX_PAN_SPEED = 0x12   # Pan motor max speed
    MAX_TILT_SPEED = 0x0F  # Tilt motor max speed
    
    # 4. Object Detection Settings
    TARGET_CLASS_NAME = "action"  # Replace with your target class name
    
    # NEW: Zone-based tracking settings
    ZONE_X_THRESHOLD = 0.30  # ±30% of screen width for switching zones
    SWITCH_DEBOUNCE_SECONDS = 0.5  # Wait before switching zones
    
    # Target loss recovery settings
    SCAN_DURATION_SECONDS = 2.0  # How long to scan in each direction
    SCAN_SPEED_MULTIPLIER = 1.5  # Scan faster than normal tracking

    # NEW: Target recovery protocol settings (directional-persistent mode)
    TARGET_LOST_THRESHOLD_FRAMES = 3       # Frames to confirm target lost before initiating recovery
    RECOVERY_SCAN_SPEED_NORMALIZED = 0x18   # Recovery scan speed (~2.5x faster than normal tracking)
    TILT_STOP_CODE = 0x03                   # VISCA stop code for tilt during horizontal recovery scan


# =============================================================================
# ENCODER-BASED ENDSTOP CONFIGURATION
# =============================================================================
# ⚠️ IMPORTANT: These are PLACEHOLDER VALUES - MUST BE CALIBRATED ON PHYSICAL CAMERA
# 
# Calibration workflow:
# 1. Center camera physically, run initialization to record center position
# 2. Manually pan camera to physical endstop in each direction
# 3. Check encoder delta values and adjust limits accordingly
#
# Format: ±value (absolute value used for comparison, e.g., ±100 means range is -100 to +100)
ENCODER_PAN_LIMIT = 100         # PLACEHOLDER - Pan endstop threshold (encoder steps), represents ± limit
ENCODER_TILT_LIMIT = 500        # PLACEHOLDER - Tilt endstop threshold (encoder steps), represents ± limit


# Home position timestamp when camera is initialized/centered
HOME_POSITION_TIMESTAMP = None

# Cumulative pan offset from home position (in arbitrary units, converted to angle)
CUMULATIVE_PAN_OFFSET_X = 0.0

# Angle limit in degrees from home center - DO NOT CHANGE DURING OPERATION
ANGLE_LIMIT_DEGREES = 38

# TODO: Calibrate these values based on actual camera-to-sensor distance
# ESTIMATED_PAN_DISTANCE_FULL_SCREEN is the horizontal distance (in mm) that 
# corresponds to moving the camera so the target travels one full screen width
ESTIMATED_PAN_DISTANCE_FULL_SCREEN = 100  # Placeholder - measure on physical camera

# TODO: This is an average pan velocity when tracking a stationary target
AVG_PAN_VELOCITY = 50.0  # Placeholder in arbitrary units per second

# Toggle this to enable/disable angle visualization overlay (single-line change!)
DEBUG_ANGLE_TRACKING = True  # Set DEBUG_ANGLE_TRACKING = True to enable


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

# Device selection for model inference
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize VISCA controller with encoder support
visca = CanonVISCAEncoderController(camera_ip=Settings.CAMERA_IP)


# =============================================================================
# ANGLE TRACKING: FIXED-CENTER IMPLEMENTATION
# =============================================================================

def initialize_camera_fixed_center():
    """
    Initialize camera with fixed-center pan tracking.
    
    Sends VISCA stop command to center camera, records home timestamp,
    and sets midpoint for encoder-based relative tracking.
    """
    print("[ENCODER] Initializing camera at fixed center...")
    
    # Send VISCA stop command (stops current motor movement)
    visca.stop()
    
    # Record encoder position at home (center) - CRITICAL FOR ENDSTOP PROTECTION
    global center_pan_encoder, center_tilt_encoder
    
    pan, tilt = visca.get_position()
    
    if pan is not None and tilt is not None:
        center_pan_encoder = pan
        center_tilt_encoder = tilt
        
        # Set midpoint for relative tracking calculations
        visca.set_midpoint()
        
        print(f"[ENCODER] Center position recorded:")
        print(f"  Absolute Pan: {center_pan_encoder}, Tilt: {center_tilt_encoder}")
        print(f"  [NOTE] These are placeholder limits (±{ENCODER_PAN_LIMIT}, ±{ENCODER_TILT_LIMIT})")
        print(f"      Calibrate by panning to physical endstop and checking deltas!")
    else:
        # NO FALLBACK - Encoder is required for V2 operation
        exit("ERROR: Encoder query failed at initialization - tracking cannot continue without encoder feedback")
    
    # Record home timestamp and zero cumulative offset
    global HOME_POSITION_TIMESTAMP, CUMULATIVE_PAN_OFFSET_X
    
    if HOME_POSITION_TIMESTAMP is None:
        HOME_POSITION_TIMESTAMP = time.time()
    
    CUMULATIVE_PAN_OFFSET_X = 0.0
    
    # Log configuration summary
    print(f"[ENCODER] Home position initialized at {time.strftime('%H:%M:%S')}")
    print(f"[ENCODER] Pan limit: ±{ENCODER_PAN_LIMIT} encoder steps (PLACEHOLDER)")
    print(f"[ENCODER] Tilt limit: ±{ENCODER_TILT_LIMIT} encoder steps (PLACEHOLDER)")


def calculate_current_angle(cumulative_offset, time_since_home):
    """
    Convert cumulative offset and elapsed time to estimated angle in degrees.
    
    Args:
        cumulative_offset: Current pan offset from home (in arbitrary units)
        time_since_home: Time elapsed since last centering (seconds)
    
    Returns:
        Estimated current angle in degrees from home position
    """
    if HOME_POSITION_TIMESTAMP is None:
        return 0.0
    
    # Calculate angle based on cumulative offset and velocity
    estimated_angle = (cumulative_offset / ESTIMATED_PAN_DISTANCE_FULL_SCREEN) * \
                      ANGLE_LIMIT_DEGREES * 2
    
    # Clamp to valid range
    estimated_angle = max(-ANGLE_LIMIT_DEGREES, min(ANGLE_LIMIT_DEGREES, estimated_angle))
    
    return estimated_angle


def estimate_pan_velocity_and_distance():
    """
    Estimate current pan velocity and distance from home using accumulated tracking.
    
    Returns:
        tuple of (estimated_distance_from_home, estimated_velocity)
    """
    if HOME_POSITION_TIMESTAMP is None:
        time_since_home = 0.0
    else:
        time_since_home = time.time() - HOME_POSITION_TIMESTAMP
    
    # Estimate velocity based on accumulated offset over time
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


# Get absolute path to model file relative to script location
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = (
    SCRIPT_DIR / SCRIPT_DIR / "Setv9_v5_E300_ActionBallUpWeightP55.pt"
)
print(f"Loading model from: {MODEL_PATH}")
model = load_model(MODEL_PATH)


# =============================================================================
# THREADED CAMERA STREAM (Low-Latency RTSP)
# =============================================================================

class ThreadedRTSPStream:
    """Background thread for continuous RTSP frame capture (zero-copy)."""
    
    def __init__(self, url):
        # Optimize opencv parameters for lower-latency streaming
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, -1)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, -1)
        
        # Initial read for resolution check
        self.status, self.frame = self.cap.read()
        self.stopped = False
        self.lock = threading.Lock()
        
        # Use Event instead of Lock for faster thread signaling
        self._frame_ready = threading.Event()
        
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()
    
    def update(self):
        """Background thread: continuously read frames (minimal overhead)."""
        while not self.stopped:
            if not self.cap.isOpened():
                break
            status, frame = self.cap.read()
            if status and frame is not None:
                with self.lock:
                    self.frame = frame
                    self.status = status
                # Signal main thread that new frame is available
                self._frame_ready.set()
            else:
                self._frame_ready.clear()
    
    def read(self, wait=False):
        """Thread-safe frame access with optional waiting."""
        if wait and self._frame_ready.wait(timeout=0.1):
            with self.lock:
                return self.status, self.frame
        return self.read_no_wait()
    
    def read_no_wait(self):
        """Non-blocking frame access (fastest path)."""
        with self.lock:
            if self.frame is not None:
                return self.status, self.frame.copy()
            return self.status, None
    
    def stop(self):
        """Release camera resources."""
        self.stopped = True
        self._frame_ready.clear()
        self.cap.release()


# =============================================================================
# MAIN EXECUTION LOOP
# =============================================================================

# Initialize camera input (supports both RTSP stream and video files)
if Settings.VIDEO_FILE_PATH:
    # Video file mode - use standard OpenCV
    print(f"[INPUT] Using video file: {Settings.VIDEO_FILE_PATH}")
    stream = cv2.VideoCapture(Settings.VIDEO_FILE_PATH)
    stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    stream.set(cv2.CAP_PROP_FPS, 30)
else:
    # RTSP stream mode - use ThreadedRTSPStream for low latency
    print(f"[INPUT] Using RTSP stream: {Settings.RTSP_URL}")
    stream = ThreadedRTSPStream(Settings.RTSP_URL)

# Give video file time to initialize (non-blocking approach)
if not Settings.VIDEO_FILE_PATH:
    time.sleep(0.5)

ret, initial_frame = stream.read()
if initial_frame is None:
    print("Error: Unable to open input source (video file or camera).")
    exit()

height, width, _ = initial_frame.shape
screen_center_x = width // 2
screen_center_y = height // 2

frame_count = 0
latest_result = None

# Pre-convert target class to lowercase (avoid repeated string ops in loop)
target_class_lower = Settings.TARGET_CLASS_NAME.lower()

# Zone state tracking for horizontal switching
current_zone = "center"      # "left", "right", "center"
last_switch_time = 0         # Timestamp of last zone switch
target_last_x = screen_center_x  # Last known target X position before loss
target_lost_side = 0         # -1 (left), +1 (right), 0 (unknown)

# Angle tracking state
angle_tracking_initialized = False
last_frame_angle_debug = None

# Encoder state tracking (initialized at camera center)
center_pan_encoder = 0
center_tilt_encoder = 0

# Target recovery protocol state variables
target_missed_count = 0          # Counter for consecutive frames without target
in_recovery_scan = False         # True when in directional-persistent recovery mode
recovery_scan_direction = 0      # -1 (left), +1 (right), 0 (unknown)


print("=" * 60)
print("Canon CR-N300 Auto-Tracking System V2 (Encoder-Based Endstops)")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print(f"Zone Threshold: ±{Settings.ZONE_X_THRESHOLD*100}% from center")
print(f"Switch Debounce: {Settings.SWITCH_DEBOUNCE_SECONDS}s")
print("Recovery Mode: Directional-persistent scan until target found or endstop approached")
print(f"[ENCODER] Pan Endstop Limit: ±{ENCODER_PAN_LIMIT} (PLACEHOLDER - CALIBRATION NEEDED)")
print(f"[ENCODER] Tilt Endstop Limit: ±{ENCODER_TILT_LIMIT} (PLACEHOLDER - CALIBRATION NEEDED)")

# Initialize angle tracking if not already done
if not angle_tracking_initialized:
    initialize_camera_fixed_center()
    angle_tracking_initialized = True


print("=" * 60)

while True:
    # Optimized frame read with event-based synchronization (adapted for both RTSP and file)
    ret, frame = stream.read() if Settings.VIDEO_FILE_PATH else stream.read(wait=True)
    if not ret or frame is None:
        print("[WARNING] Failed to read frame from input source")
        break
    
    frame_count += 1
    
    # Run inference on every second frame to optimize pipeline load
    if frame_count % 2 == 0:
        try:
            results = model(frame, device=device, verbose=False)
            latest_result = results[0]
        except Exception as e:
            print(f"[WARNING] Model inference error: {e}")
            latest_result = None
    
    target_found = False
    annotated_frame = frame.copy()
    
    # Query encoder positions for this frame (needed for both tracking and debug display)
    try:
        pan_encoder, tilt_encoder = visca.get_position()
    except Exception as e:
        print(f"[ERROR] Encoder query failed: {e}")
        pan_encoder, tilt_encoder = None, None
    
    # Draw bounding boxes first (only if inference completed)
    if latest_result is not None:
        annotated_frame = latest_result.plot(img=annotated_frame)
        
        # Optimize: iterate boxes and filter for target class in one pass
        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            
            # Fast string comparison (pre-converted to lowercase)
            if class_name != target_class_lower:
                continue
            
            target_found = True
            
            # Direct access to xyxy coordinates without list conversion
            coords = box.xyxy[0]
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            target_x, target_y = (x1 + x2) // 2, (y1 + y2) // 2
            
            # Draw Target Lock Indicator
            cv2.circle(annotated_frame, (target_x, target_y), 8, (0, 0, 255), -1)
            cv2.line(annotated_frame, (screen_center_x, screen_center_y),
                     (target_x, target_y), (0, 255, 255), 2)
            
            # Calculate offset from center
            error_x = target_x - screen_center_x
            error_y = target_y - screen_center_y
            
            # ENCODER-BASED ENDSTOP PROTECTION (CRITICAL!)
            if pan_encoder is not None and tilt_encoder is not None:
                # Calculate relative positions from center encoder
                rel_pan = pan_encoder - center_pan_encoder
                rel_tilt = tilt_encoder - center_tilt_encoder
                
                print(f"[ENCODER DEBUG] Current: Pan={rel_pan}, Tilt={rel_tilt}")
                
                # Check PAN endstop - BLOCK movement if at limit (PLACEHOLDER LIMITS)
                if abs(rel_pan) > ENCODER_PAN_LIMIT:
                    pan_speed = 0x00  # BLOCK horizontal movement at limit
                    print(f"[ENDSTOP] PAN LIMIT! Delta={rel_pan}, Limit=±{ENCODER_PAN_LIMIT}")
                else:
                    # Normal tracking speed calculation
                    if abs(error_x) > Settings.DEADBAND_X:
                        pan_dir = 0x02 if error_x > 0 else 0x01
                        pan_ratio = min(abs(error_x) / screen_center_x, 1.0)
                        pan_speed = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 0x02)
                    else:
                        pan_dir = 0x03  # Stop
                        pan_speed = 0x00
                
                # Check TILT endstop - BLOCK movement if at limit (PLACEHOLDER LIMITS)
                if abs(rel_tilt) > ENCODER_TILT_LIMIT:
                    tilt_speed = 0x00  # BLOCK vertical movement at limit
                    print(f"[ENDSTOP] TILT LIMIT! Delta={rel_tilt}, Limit=±{ENCODER_TILT_LIMIT}")
                else:
                    # Normal tracking speed calculation
                    if abs(error_y) > Settings.DEADBAND_Y:
                        tilt_dir = 0x02 if error_y > 0 else 0x01
                        tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                        tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 0x02)
                    else:
                        tilt_dir = 0x03  # Stop
                        tilt_speed = 0x00
                    
            else:
                # Encoder failed - use default speeds (no endstop protection!)
                print("[WARNING] Encoder query failed - using default speeds without endstop protection")
                
                if abs(error_x) > Settings.DEADBAND_X:
                    pan_dir = 0x02 if error_x > 0 else 0x01
                    pan_ratio = min(abs(error_x) / screen_center_x, 1.0)
                    pan_speed = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 0x02)
                else:
                    pan_dir = 0x03
                    pan_speed = 0x00
                
                tilt_dir = 0x02 if error_y > 0 else 0x01
                tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 0x02)
            
            # Send VISCA command with calculated speeds
            visca.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
            break
    
    # Zone-based tracking logic (NEW)
    if target_found:
        # Determine current zone based on percentage from center
        if error_x > screen_center_x * Settings.ZONE_X_THRESHOLD:
            target_zone = "right"
        elif error_x < -screen_center_x * Settings.ZONE_X_THRESHOLD:
            target_zone = "left"
        else:
            target_zone = "center"
        
        # Check if zone changed (debounce logic)
        if current_zone != target_zone:
            time_elapsed = time.time() - last_switch_time
            if time_elapsed >= Settings.SWITCH_DEBOUNCE_SECONDS:
                # Jump camera to new position based on last known target
                
                # Get encoder position before zone switch for endstop check
                pan_encoder, _ = visca.get_position()
                
                # ENCODER-BASED ENDSTOP PROTECTION FOR ZONE SWITCHES
                if pan_encoder is not None:
                    current_rel_pan = pan_encoder - center_pan_encoder
                    
                    x_delta = target_last_x - screen_center_x
                    # Estimate new offset after jump
                    estimated_new_offset = current_rel_pan + (x_delta * Settings.MAX_PAN_SPEED / screen_center_x)
                    
                    # Check if zone switch would exceed encoder limit (PLACEHOLDER LIMIT)
                    if abs(estimated_new_offset) > ENCODER_PAN_LIMIT:
                        visca.stop()
                        print(f"[ENDSTOP ZONE] Blocked! Current={current_rel_pan}, EstimatedNew={estimated_new_offset:.1f}")
                    else:
                        # Proceed with zone switch normally
                        y_delta = screen_center_y - target_y  # Invert Y for VISCA
                        
                        pan_speed = min(abs(x_delta) // 20, Settings.MAX_PAN_SPEED)
                        tilt_speed = abs(y_delta) // 15 if y_delta > 0 else 0x03
                        
                        pan_dir = 2 if x_delta > 0 else 1
                        tilt_dir = 2 if y_delta > 0 else 1
                        
                        visca.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                        
                        current_zone = target_zone
                        last_switch_time = time.time()
                        target_lost_side = 0  # Reset scan direction
    
    # Target recovery protocol (directional-persistent with endstop protection)
    elif not in_recovery_scan and frame_count % 2 == 0:
        # Check if target has been lost (using 3-frame threshold to prevent false positives)
        if target_missed_count >= Settings.TARGET_LOST_THRESHOLD_FRAMES:
            in_recovery_scan = True
            recovery_scan_direction = target_lost_side if target_lost_side != 0 else (-1 if target_last_x < screen_center_x else 1)
            target_missed_count = 0  # Reset counter
            
            # Start directional-persistent recovery scan at faster speed
            if recovery_scan_direction < 0:  # Scan left
                pan_dir, tilt_dir = 0x01, Settings.TILT_STOP_CODE
            else:  # Scan right
                pan_dir, tilt_dir = 0x02, Settings.TILT_STOP_CODE
            
            visca.move(pan_dir, tilt_dir, 
                       Settings.RECOVERY_SCAN_SPEED_NORMALIZED, 
                       Settings.TILT_STOP_CODE)
        
        target_missed_count += 1  # Increment counter if we haven't found target in this frame
    
    elif in_recovery_scan:
        # Continue scanning in the same direction until target is found or endstop approached
        
        # Check if target was found (reset recovery mode)
        if target_found:
            in_recovery_scan = False
            target_missed_count = 0
            visca.stop()
        else:
            # ENCODER-BASED ENDSTOP PROTECTION DURING RECOVERY SCAN
            try:
                pan_encoder, _ = visca.get_position()
                
                if pan_encoder is not None:
                    current_rel_pan = pan_encoder - center_pan_encoder
                    
                    # Safety margin of 15% (reverse when delta exceeds ±85 out of ±100)
                    safety_margin = ENCODER_PAN_LIMIT * 0.15
                    recovery_limit = ENCODER_PAN_LIMIT - safety_margin
                    
                    if abs(current_rel_pan) > recovery_limit:
                        # Check if we're approaching the endstop in scanning direction
                        should_reverse = False
                        if recovery_scan_direction < 0 and current_rel_pan < -recovery_limit:
                            should_reverse = True  # Approaching left endstop
                        elif recovery_scan_direction > 0 and current_rel_pan > recovery_limit:
                            should_reverse = True  # Approaching right endstop
                        
                        if should_reverse:
                            visca.stop()
                            print(f"[RECOVERY ENDSTOP] Reversing scan! Delta={current_rel_pan:.1f}, Limit=±{recovery_limit:.1f}")
                            in_recovery_scan = False
                            target_missed_count = 0
                    else:
                        # Continue scanning in the same direction
                        pan_dir, tilt_dir = (0x01 if recovery_scan_direction < 0 else 0x02), Settings.TILT_STOP_CODE
                        
                        visca.move(pan_dir, tilt_dir, 
                                   Settings.RECOVERY_SCAN_SPEED_NORMALIZED, 
                                   Settings.TILT_STOP_CODE)
            except Exception as e:
                print(f"[ERROR] Encoder query failed during recovery scan: {e}")
                visca.stop()
    else:
        visca.stop()
    
    # Only stop if no target found and not in recovery scan (avoids constant stop/start cycling)
    if not target_found and not in_recovery_scan:
        visca.stop()
    
    # Draw deadband box and center crosshair
    cv2.rectangle(annotated_frame,
                  (screen_center_x - Settings.DEADBAND_X, screen_center_y - Settings.DEADBAND_Y),
                  (screen_center_x + Settings.DEADBAND_X, screen_center_y + Settings.DEADBAND_Y),
                  (255, 255, 0), 1)
    cv2.drawMarker(annotated_frame, (screen_center_x, screen_center_y),
                   (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
    
    # Draw zone boundaries (red dashed lines at ±30%) - Option C active
    zone_x = int(screen_center_x * Settings.ZONE_X_THRESHOLD)
    cv2.line(annotated_frame, 
             (int(screen_center_x - zone_x), 0), 
             (int(screen_center_x - zone_x), height), 
             (0, 255, 0), 2)  # Left boundary
    cv2.line(annotated_frame, 
             (int(screen_center_x + zone_x), 0), 
             (int(screen_center_x + zone_x), height), 
             (0, 255, 0), 2)  # Right boundary
    
    # Draw current zone indicator
    cv2.rectangle(annotated_frame,
                  (10, 10),
                  (zone_x * 2, 40),
                  (0, 255, 0), 1 if current_zone == "center" else (255, 255, 0))
    cv2.putText(annotated_frame, f"Z: {current_zone.upper()}", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw recovery scan state indicator
    if in_recovery_scan:
        cv2.putText(annotated_frame, "RECOVERING...", (width - 150, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
        
        # Draw recovery direction indicator arrow
        if target_last_x < screen_center_x:
            cv2.arrowedLine(annotated_frame, (screen_center_x, screen_center_y), 
                           (int(screen_center_x + 100), screen_center_y),
                           (0, 0, 255), 3, tipLength=0.5)
        else:
            cv2.arrowedLine(annotated_frame, (screen_center_x, screen_center_y), 
                           (int(screen_center_x - 100), screen_center_y),
                           (0, 0, 255), 3, tipLength=0.5)

    # Draw encoder debug info (optional)
    if pan_encoder is not None and tilt_encoder is not None:
        rel_pan = pan_encoder - center_pan_encoder
        rel_tilt = tilt_encoder - center_tilt_encoder
        
        cv2.putText(annotated_frame, f"ENC PAN: {rel_pan}", (10, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"ENC TILT: {rel_tilt}", (10, 110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # Draw angle-based pan endstop visualization (toggle via DEBUG_ANGLE_TRACKING)
    if DEBUG_ANGLE_TRACKING and angle_tracking_initialized:
        # Calculate current estimated angle
        time_since_home = time.time() - HOME_POSITION_TIMESTAMP
        current_angle = calculate_current_angle(CUMULATIVE_PAN_OFFSET_X, time_since_home)
        
        # Update debug display only when changed to reduce flicker
        if last_frame_angle_debug is not None and abs(current_angle - last_frame_angle_debug) < 0.1:
            pass  # Skip update if angle hasn't changed significantly
        else:
            last_frame_angle_debug = current_angle
            
            # Draw orange boundary lines at ±38° (visual representation on screen)
            boundary_fraction = ANGLE_LIMIT_DEGREES / 2  # 38 degrees from center
            boundary_pixel_x = int(width * boundary_fraction / ANGLE_LIMIT_DEGREES)
            
            cv2.line(annotated_frame,
                     (boundary_pixel_x, 0),
                     (boundary_pixel_x, height),
                     (0, 165, 255), 3)  # Orange left boundary
            
            cv2.line(annotated_frame,
                     (width - boundary_pixel_x, 0),
                     (width - boundary_pixel_x, height),
                     (0, 165, 255), 3)  # Orange right boundary
            
            # Draw warning line if within 10% of threshold (±3.4 degrees)
            warning_fraction = (ANGLE_LIMIT_DEGREES * 0.9) / ANGLE_LIMIT_DEGREES
            warning_pixel_x = int(width * warning_fraction / ANGLE_LIMIT_DEGREES)
            
            cv2.line(annotated_frame,
                     (warning_pixel_x, 0),
                     (warning_pixel_x, height),
                     (255, 165, 0), 2)  # Yellow warning
            
            # Top-left display: angle counter and limit indicator
            cv2.putText(annotated_frame, f"PAN: {current_angle:+.1f}°", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(annotated_frame, f"LIM: ±{ANGLE_LIMIT_DEGREES}°", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Warning message when within 10% of threshold
            if abs(current_angle) > ANGLE_LIMIT_DEGREES * 0.9:
                warning_text = f"WARNING: {int(100 - (abs(current_angle)/ANGLE_LIMIT_DEGREES*100))}%"
                cv2.putText(annotated_frame, warning_text, (10, height-30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    cv2.imshow("Canon CR-N300 Auto-Tracking V2", annotated_frame)
    
    # Optimized waitKey: only poll for exit key periodically
    if frame_count % 5 == 0:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            visca.stop()
            print("\nExiting...")
            break

stream.stop() if hasattr(stream, 'stop') else stream.release()
cv2.destroyAllWindows()
