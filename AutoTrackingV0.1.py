import threading
import time
import cv2
import torch
from ultralytics import YOLO
from pathlib import Path
from visca_control import CanonViscaController


# =============================================================================
# CONFIGURATION CONSTANTS
# =============================================================================

class Settings:
    """Centralized configuration for camera, tracking, and model settings."""
    
    # 1. Camera & Network Setup
    CAMERA_IP = "192.168.2.163"
    RTSP_URL = "rtsp://admin:yourpassword@192.168.2.163/rtpstream/config1"
    
    # 2. Tracking Deadband & Speed Settings (pixels from center before movement)
    DEADBAND_X = 60   # Left/right tolerance before panning
    DEADBAND_Y = 50   # Up/down tolerance before tilting
    
    # 3. VISCA Speed Control (hex values: 0x01=slow, 0x18=fast)
    MAX_PAN_SPEED = 0x12   # Pan motor max speed
    MAX_TILT_SPEED = 0x0F  # Tilt motor max speed
    
    # 4. Object Detection Settings
    TARGET_CLASS_NAME = "person"  # Replace with your target class name


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

# Device selection for model inference
device = "mps" if torch.backends.mps.is_available() else "cpu"

# Initialize VISCA controller
visca = CanonViscaController(camera_ip=Settings.CAMERA_IP)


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
        # Optimize opencv parameters for lower-latency streaming
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)  # Cap FPS to prevent overload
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
                    self.frame = frame  # No copy - direct reference for efficiency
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
    
    def stop(self):
        """Release camera resources."""
        self.stopped = True
        self.cap.release()


# =============================================================================
# MAIN EXECUTION LOOP
# =============================================================================

stream = ThreadedRTSPStream(Settings.RTSP_URL)

# Give thread time to initialize (non-blocking approach)
time.sleep(0.5)  # Reduced from 1s for faster startup
ret, initial_frame = stream.read_no_wait()
if initial_frame is None:
    print("Error: Unable to connect to RTSP stream.")
    exit()

height, width, _ = initial_frame.shape
screen_center_x = width // 2
screen_center_y = height // 2

frame_count = 0
latest_result = None

# Pre-convert target class to lowercase (avoid repeated string ops in loop)
target_class_lower = Settings.TARGET_CLASS_NAME.lower()

print("=" * 60)
print("Canon CR-N300 Auto-Tracking System")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print("=" * 60)

while True:
    # Optimized frame read with event-based synchronization
    ret, frame = stream.read(wait=True)
    if not ret or frame is None:
        continue
    
    frame_count += 1
    
    # Run inference on every second frame to optimize pipeline load
    if frame_count % 2 == 0:
        results = model(frame, device=device, verbose=False)
        latest_result = results[0]
    
    target_found = False
    annotated_frame = frame.copy()
    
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
            
            # Optimize: pre-calculate deadband comparisons once
            if abs(error_x) > Settings.DEADBAND_X:
                pan_dir = 0x02 if error_x > 0 else 0x01
                pan_ratio = min(abs(error_x) / screen_center_x, 1.0)
                pan_speed = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 0x02)
            else:
                pan_dir = 0x03  # Stop
            
            if abs(error_y) > Settings.DEADBAND_Y:
                tilt_dir = 0x02 if error_y > 0 else 0x01
                tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 0x02)
            else:
                tilt_dir = 0x03  # Stop
            
            visca.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
            break
    
    # Only stop if no target found (avoids constant stop/start cycling)
    if not target_found:
        visca.stop()
    
    # Draw deadband box and center crosshair
    cv2.rectangle(annotated_frame,
                  (screen_center_x - Settings.DEADBAND_X, screen_center_y - Settings.DEADBAND_Y),
                  (screen_center_x + Settings.DEADBAND_X, screen_center_y + Settings.DEADBAND_Y),
                  (255, 255, 0), 1)
    cv2.drawMarker(annotated_frame, (screen_center_x, screen_center_y),
                   (255, 0, 0), cv2.MARKER_CROSS, 20, 2)
    
    cv2.imshow("Canon CR-N300 Auto-Tracking", annotated_frame)
    
    # Optimized waitKey: only poll for exit key periodically
    if frame_count % 5 == 0:
        if cv2.waitKey(1) & 0xFF == ord("q"):
            visca.stop()
            print("\nExiting...")
            break

stream.stop()
cv2.destroyAllWindows()
