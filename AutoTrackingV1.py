"""
AutoTrackingV1.py
==================
Canon CR-N300 Auto-Tracking System using XC Protocol with encoder-based tracking.

This script controls a Canon PTZ camera via HTTP XC Protocol for live RTSP streams.
Uses hardcoded encoder values (-38 center, -3819 left, +3819 right) for 100% range utilization.
"""

import collections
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
    ENCODER_POLL_HZ = 10  # Background polling rate for info.cgi
    
    # 2. Tracking Deadband & Speed Settings (pixels from center before movement)
    DEADBAND_X = 60    # Left/right tolerance before movement
    DEADBAND_Y = 100   # Up/down tolerance
    
    # 3. Speed Control (Canon CR-N300 XC protocol range: 1 to 100)
    MAX_PAN_SPEED = 60    # Pan motor max speed (1-100)
    MAX_TILT_SPEED = 12   # Tilt motor max speed (1-100)
    
    # 4. Object Detection Settings
    TARGET_CLASS_NAME = "action"  # Replace with your target class name
    
    # Zone-based tracking settings
    ZONE_X_THRESHOLD = 0.30       # ±30% of screen width for switching zones
    SWITCH_DEBOUNCE_SECONDS = 0.5 # Wait before switching zones
    
    # Target loss recovery settings
    SCAN_DURATION_SECONDS = 2.0   # How long to scan in each direction
    SCAN_SPEED_MULTIPLIER = 1.5   # Scan faster than normal tracking


# =============================================================================
# ENCODER TRACKING SETTINGS
# =============================================================================

CENTER_ENCODER = -38          # Encoder value at center position
LEFT_ENDSTOP = -3819          # Left endstop encoder value
RIGHT_ENDSTOP = 3819          # Right endstop encoder value
SAFE_LIMIT_STEPS = 3819       # Maximum encoder delta from center in steps

DEBUG_ENCODER_TRACKING = True
CONTROLLER_MODE = "real"
ENABLE_MODEL_INFERENCE = True


# =============================================================================
# CANON XC PROTOCOL CONTROLLER
# =============================================================================

class CanonXCController:
    """
    HTTP Controller for Canon PTZ cameras using the Canon XC Protocol.
    Uses non-blocking HTTP requests for movement and a background thread for encoder polling.
    """
    def __init__(self, camera_ip: str, port: int = 80, username: str = None,
                 password: str = None, poll_hz: float = 10.0):
        self.camera_ip = camera_ip
        self.port = port
        self.username = username
        self.password = password
        self.last_cmd = None
        self._cmd_lock = threading.Lock()
        self._pos_lock = threading.Lock()
        self._stopped = False

        self._cached_position = {"pan": CENTER_ENCODER, "tilt": 0, "zoom": 0}

        if self.username and self.password:
            base_url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/"
            password_mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            password_mgr.add_password(None, base_url, self.username, self.password)
            handler = urllib.request.HTTPDigestAuthHandler(password_mgr)
            opener = urllib.request.build_opener(handler)
            urllib.request.install_opener(opener)

        # Start background encoder polling thread so main loop never blocks on HTTP
        self._poll_interval = 1.0 / poll_hz if poll_hz > 0 else 0.1
        self._poll_thread = threading.Thread(target=self._poll_encoder_loop, daemon=True)
        self._poll_thread.start()

    def _poll_encoder_loop(self):
        while not self._stopped:
            try:
                pos = self.get_encoder_position()
                with self._pos_lock:
                    self._cached_position = pos
            except Exception:
                pass
            time.sleep(self._poll_interval)

    def get_cached_position(self) -> dict:
        """Returns latest encoder position instantly without network blocking."""
        with self._pos_lock:
            return self._cached_position.copy()

    def _send_request(self, params: dict):
        query = urllib.parse.urlencode(params)
        url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/control.cgi?{query}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Python-XC-Client"})
            with urllib.request.urlopen(req, timeout=0.5):
                pass
        except Exception as e:
            print(f"[XC ERROR] HTTP request failed: {e}")

    def _send_async(self, params: dict):
        """Dispatches command in a background thread and ignores duplicate commands."""
        cmd_tuple = tuple(sorted(params.items()))
        with self._cmd_lock:
            if cmd_tuple == self.last_cmd:
                return
            self.last_cmd = cmd_tuple

        threading.Thread(target=self._send_request, args=(params,), daemon=True).start()

    def move(self, pan_direction: int, tilt_direction: int, pan_speed: int, tilt_speed: int):
        """
        Translates directional pan/tilt inputs into Canon XC HTTP drive commands.
        Directions: 1/0x01 = Left/Up, 2/0x02 = Right/Down, 3/0x03 = Stop
        """
        params = {}

        if pan_direction in (1, 0x01) and pan_speed > 0:
            params["pan"] = "left"
            params["pan.speed"] = max(1, min(int(pan_speed), 100))
        elif pan_direction in (2, 0x02) and pan_speed > 0:
            params["pan"] = "right"
            params["pan.speed"] = max(1, min(int(pan_speed), 100))
        else:
            params["pan"] = "stop"

        if tilt_direction in (1, 0x01) and tilt_speed > 0:
            params["tilt"] = "up"
            params["tilt.speed"] = max(1, min(int(tilt_speed), 100))
        elif tilt_direction in (2, 0x02) and tilt_speed > 0:
            params["tilt"] = "down"
            params["tilt.speed"] = max(1, min(int(tilt_speed), 100))
        else:
            params["tilt"] = "stop"

        self._send_async(params)

    def stop(self):
        """Sends immediate stop command for both Pan and Tilt."""
        self._send_async({"pan": "stop", "tilt": "stop"})

    def close(self):
        self._stopped = True
        self.stop()

    def get_encoder_position(self) -> dict:
        """Queries the camera position metadata from info.cgi endpoint."""
        url = f"http://{self.camera_ip}:{self.port}/-wvhttp-01-/info.cgi"
        req = urllib.request.Request(url, headers={"User-Agent": "Python-XC-Client"})
        with urllib.request.urlopen(req, timeout=1.0) as resp:
            body = resp.read().decode("utf-8")
            data = {}
            for line in body.splitlines():
                if "=" in line:
                    k, v = line.replace(":=", "=").split("=", 1)
                    data[k.strip()] = v.strip()
            return {
                "pan": int(data.get("c.1.pan", CENTER_ENCODER)),
                "tilt": int(data.get("c.1.tilt", 0)),
                "zoom": int(data.get("c.1.zoom", 0)),
            }


# =============================================================================
# GLOBAL INITIALIZATION
# =============================================================================

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"[CONTROLLER] Using real XC Protocol controller (CONTROLLER_MODE={CONTROLLER_MODE})")
xc_controller = CanonXCController(
    camera_ip=Settings.CAMERA_IP,
    port=Settings.XC_PORT,
    username=Settings.XC_USERNAME,
    password=Settings.XC_PASSWORD,
    poll_hz=Settings.ENCODER_POLL_HZ,
)


def initialize_camera_fixed_center():
    """Sends stop command via XC protocol, queries initial encoder position, and logs limits."""
    print("[ENCODER TRACKING] Initializing camera at fixed center...")
    xc_controller.stop()

    try:
        encoder_values = xc_controller.get_encoder_position()
        current_pan = encoder_values["pan"]
        print(
            f"[ENCODER TRACKING] Current encoder position: pan={current_pan}, "
            f"tilt={encoder_values['tilt']}, zoom={encoder_values['zoom']}"
        )
        print(f"[ENCODER TRACKING] Center encoder value: {CENTER_ENCODER}")
        print(f"[ENCODER TRACKING] Left endstop: {LEFT_ENDSTOP} (delta: {LEFT_ENDSTOP - CENTER_ENCODER:+d} steps)")
        print(f"[ENCODER TRACKING] Right endstop: {RIGHT_ENDSTOP} (delta: {RIGHT_ENDSTOP - CENTER_ENCODER:+d} steps)")
    except Exception as e:
        print(f"[FALLBACK] Encoder query failed, using default values: {e}")

    print(f"[ENCODER TRACKING] Safe limit: ±{SAFE_LIMIT_STEPS} encoder steps from center")


def load_model(model_path):
    """Load YOLO model with error handling."""
    try:
        return YOLO(str(model_path))
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
        exit()


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "Setv9_v5_E300_ActionBallUpWeightP55.pt"

# =============================================================================
# THREADED CAMERA STREAM (Low-Latency RTSP)
# =============================================================================

class ThreadedRTSPStream:
    """Background thread for continuous RTSP frame capture."""
    
    def __init__(self, url):
        self.cap = cv2.VideoCapture(url)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        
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
# BACKGROUND INFERENCE WORKER (Low-Latency, Non-Blocking)
# =============================================================================

class InferenceWorker:
    """Runs YOLO inference in a dedicated background thread.

    The control loop pushes frames onto a bounded queue and never blocks on
    inference; the latest completed result is exposed via get_latest(). This
    preserves the original "inference every 2nd frame" cadence (the caller gates
    submissions) while removing inference latency from the hot path.
    """

    def __init__(self, model, device):
        self.model = model
        self.device = device
        # Hold at most one pending + one in-flight frame so the latest always wins.
        self._queue = collections.deque(maxlen=2)
        self._lock = threading.Lock()
        self._latest_result = None
        self._stopped = False

        if self.model is not None:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def submit(self, frame):
        """Non-blocking push of a frame for inference (drops oldest when full)."""
        try:
            self._queue.append(frame)
        except Exception:
            pass

    def get_latest(self):
        """Return the most recent completed inference result (or None)."""
        with self._lock:
            return self._latest_result

    def _run(self):
        while not self._stopped:
            try:
                frame = self._queue.popleft()
            except IndexError:
                time.sleep(0.001)
                continue
            try:
                results = self.model(frame, device=self.device, verbose=False)
                with self._lock:
                    self._latest_result = results[0]
            except Exception as e:
                print(f"[INFERENCE ERROR] {e}")

    def stop(self):
        self._stopped = True


# =============================================================================
# RENDER THREAD (Decoupled GUI Display)
# =============================================================================

class RenderThread:
    """Consumes annotated frames and owns all GUI calls.

    cv2.imshow / cv2.waitKey block the calling thread; moving them here keeps the
    control loop free of GUI contention (and avoids calling imshow from two
    threads). A 'q' keypress sets should_exit() so the control loop can shut down
    cleanly.
    """

    def __init__(self, window_name: str):
        self.window_name = window_name
        self._queue = collections.deque(maxlen=2)
        self._stopped = False
        self._should_exit = False
        self.displayed_frames = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, frame):
        """Non-blocking push of an annotated frame for display."""
        try:
            self._queue.append(frame)
        except Exception:
            pass

    def should_exit(self) -> bool:
        return self._should_exit

    def request_exit(self):
        self._stopped = True

    def _run(self):
        while not self._stopped:
            try:
                frame = self._queue.popleft()
            except IndexError:
                time.sleep(0.001)
                continue
            cv2.imshow(self.window_name, frame)
            self.displayed_frames += 1
            if self.displayed_frames % 5 == 0:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self._should_exit = True
                    break
        cv2.destroyAllWindows()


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

print("=" * 60)
print("Canon CR-N300 Auto-Tracking System (XC Protocol - Encoder Based)")
print(f"Target Class: {Settings.TARGET_CLASS_NAME.upper()}")
print(f"Deadband: X={Settings.DEADBAND_X}px, Y={Settings.DEADBAND_Y}px")
print(f"Zone Threshold: ±{Settings.ZONE_X_THRESHOLD*100}% from center")
print(f"Switch Debounce: {Settings.SWITCH_DEBOUNCE_SECONDS}s")
print(f"Recovery Mode: Scan for {Settings.SCAN_DURATION_SECONDS}s each direction")
print(f"Encoder Limits: Center={CENTER_ENCODER}, Left={LEFT_ENDSTOP}, Right={RIGHT_ENDSTOP}")
print(f"Safe Range: ±{SAFE_LIMIT_STEPS} steps from center (100%)")

initialize_camera_fixed_center()
print("=" * 60)

render_thread = RenderThread("Canon CR-N300 Auto-Tracking")

while True:
    ret, frame = stream.read(wait=True)
    if not ret or frame is None:
        continue
    
    frame_count += 1
    
    # Push even frames to the background inference worker; it stores the latest
    # completed result so this loop never blocks on YOLO.
    if inference_worker is not None and frame_count % 2 == 0:
        inference_worker.submit(frame)
    latest_result = inference_worker.get_latest() if inference_worker is not None else None
    
    target_found = False
    error_x = 0
    error_y = 0
    target_x, target_y = screen_center_x, screen_center_y
    annotated_frame = frame.copy()

    # Non-blocking read of latest cached encoder position
    current_encoder = xc_controller.get_cached_position()["pan"]
    encoder_delta = current_encoder - CENTER_ENCODER
    
    if latest_result is not None:
        annotated_frame = latest_result.plot(img=annotated_frame)
        
        for box in latest_result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id].lower()
            
            if class_name != target_class_lower:
                continue
            
            target_found = True
            in_scan_mode = False
            
            coords = box.xyxy[0]
            x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
            target_x, target_y = (x1 + x2) // 2, (y1 + y2) // 2
            target_last_x = target_x  # Keep last known X updated for zone & scan logic
            
            cv2.circle(annotated_frame, (target_x, target_y), 8, (0, 0, 255), -1)
            cv2.line(annotated_frame, (screen_center_x, screen_center_y),
                     (target_x, target_y), (0, 255, 255), 2)
            
            error_x = target_x - screen_center_x
            error_y = target_y - screen_center_y

            # Initialize speeds so they are always defined
            pan_dir = 0x03
            pan_speed = 0
            tilt_dir = 0x03
            tilt_speed = 0
            
            if abs(error_x) > Settings.DEADBAND_X:
                pan_dir = 0x02 if error_x > 0 else 0x01
                move_sign = 1 if error_x > 0 else -1
                pan_ratio = min(abs(error_x) / screen_center_x, 1.0)
                candidate_speed = max(int(pan_ratio * Settings.MAX_PAN_SPEED), 2)
                
                # Project movement in the INTENDED direction (move_sign)
                projected_encoder = current_encoder + (move_sign * candidate_speed)
                
                if move_sign > 0 and projected_encoder >= RIGHT_ENDSTOP:
                    pan_dir = 0x03
                    pan_speed = 0
                    print(f"[ENDSTOP] Right boundary hit! Encoder: {current_encoder} >= {RIGHT_ENDSTOP}")
                elif move_sign < 0 and projected_encoder <= LEFT_ENDSTOP:
                    pan_dir = 0x03
                    pan_speed = 0
                    print(f"[ENDSTOP] Left boundary hit! Encoder: {current_encoder} <= {LEFT_ENDSTOP}")
                else:
                    pan_speed = candidate_speed
                
            if abs(error_y) > Settings.DEADBAND_Y:
                tilt_dir = 0x02 if error_y > 0 else 0x01
                tilt_ratio = min(abs(error_y) / screen_center_y, 1.0)
                tilt_speed = max(int(tilt_ratio * Settings.MAX_TILT_SPEED), 2)
                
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
                x_delta = target_last_x - screen_center_x
                move_sign = 1 if x_delta > 0 else -1
                projected_encoder = current_encoder + move_sign * max(1, abs(x_delta) // 20)
                
                if (move_sign > 0 and projected_encoder >= RIGHT_ENDSTOP) or \
                   (move_sign < 0 and projected_encoder <= LEFT_ENDSTOP):
                    xc_controller.move(0x03, 0x03, 0, 0)
                    print(f"[ENDSTOP ZONE] Blocked zone switch at encoder {current_encoder}")
                else:
                    y_delta = screen_center_y - target_y
                    pan_speed = min(abs(x_delta) // 20, Settings.MAX_PAN_SPEED)
                    tilt_speed = min(abs(y_delta) // 15, Settings.MAX_TILT_SPEED) if abs(y_delta) > Settings.DEADBAND_Y else 0
                    
                    pan_dir = 2 if x_delta > 0 else 1
                    tilt_dir = 2 if y_delta > 0 else 1
                    
                    xc_controller.move(pan_dir, tilt_dir, pan_speed, tilt_speed)
                    
                    current_zone = target_zone
                    last_switch_time = time.time()
                    target_lost_side = 0
    
    elif not in_scan_mode:
        in_scan_mode = True
        scan_start_time = time.time()
        
        if target_lost_side == 0:
            target_lost_side = -1 if target_last_x < screen_center_x else 1

    if not target_found and in_scan_mode:
        scan_speed = min(int(Settings.MAX_PAN_SPEED * Settings.SCAN_SPEED_MULTIPLIER), 100)
        
        # Reverse scan direction if an encoder endstop is reached during scan
        if target_lost_side < 0 and current_encoder <= LEFT_ENDSTOP:
            target_lost_side = 1
            scan_start_time = time.time()
        elif target_lost_side > 0 and current_encoder >= RIGHT_ENDSTOP:
            target_lost_side = -1
            scan_start_time = time.time()

        if target_lost_side < 0:
            xc_controller.move(0x01, 0x03, scan_speed, 0)
        else:
            xc_controller.move(0x02, 0x03, scan_speed, 0)
        
        if (time.time() - scan_start_time) >= Settings.SCAN_DURATION_SECONDS:
            in_scan_mode = False
            target_lost_side *= -1
    
    if not target_found and not in_scan_mode:
        xc_controller.stop()
    
    # Draw overlays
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
        time_remaining = max(0, int(Settings.SCAN_DURATION_SECONDS - (time.time() - scan_start_time)))
        cv2.putText(annotated_frame, f"SCAN MODE: {time_remaining}s", (10, height - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    if DEBUG_ENCODER_TRACKING:
        warning_steps = int(SAFE_LIMIT_STEPS * 0.95)
        
        cv2.putText(annotated_frame, f"ENC: {current_encoder:+d}", (10, 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"DELTA: {encoder_delta:+d} steps", (10, 90), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(annotated_frame, f"LIM: {LEFT_ENDSTOP} to {RIGHT_ENDSTOP}", (10, 120), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        if abs(encoder_delta) > warning_steps:
            remaining_pct = max(0, int(100 - (abs(encoder_delta) / SAFE_LIMIT_STEPS * 100)))
            cv2.putText(annotated_frame, f"WARNING: {remaining_pct}% margin left", (10, height - 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Hand the fully-annotated frame to the render thread so GUI calls never
    # block the control loop.
    if render_thread is not None:
        render_thread.submit(annotated_frame)
        if render_thread.should_exit():
            print("\nExiting...")
            break

xc_controller.close()
stream.stop()
if render_thread is not None:
    render_thread.request_exit()