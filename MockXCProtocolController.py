"""
MockXCProtocolController.py
===========================
Simple mock XC Protocol controller for hardware-independent testing.

Simulates Canon XC Protocol behavior without requiring physical camera hardware.
Allows test scripts to verify tracking logic with mocked commands.
"""

import time


class MockXCProtocolController:
    """
    Mock XC Protocol controller that simulates camera behavior without hardware.
    
    Tracks simulated pan/tilt commands and encoder positions for testing.
    Provides the same interface as CanonXCProtocolController for easy swapping.
    
    Attributes:
        command_log: List of all commands sent to the "camera"
        current_pan_encoder: Simulated horizontal encoder position
        current_tilt_encoder: Simulated vertical encoder position
        pan_command_count: Count of pan commands received
        tilt_command_count: Count of tilt commands received
    """
    
    def __init__(self, camera_ip="192.168.2.163", center_encoder=-38, left_endstop=-3819, right_endstop=3819):
        """Initialize mock controller with optional camera IP for logging."""
        self.camera_ip = camera_ip
        self.command_log = []
        
        # Store endstop values for boundary protection
        self.left_endstop = left_endstop
        self.right_endstop = right_endstop
        
        # Simulated encoder positions (start at center)
        self.center_encoder = center_encoder
        self.current_pan_encoder = center_encoder
        self.current_tilt_encoder = 0
        
        # Command counters
        self.pan_command_count = 0
        self.tilt_command_count = 0
        
        print(f"[MOCK XC PROTOCOL] Initialized for camera: {camera_ip}")
        print(f"  [ENCODER] Center={center_encoder}, Left={left_endstop}, Right={right_endstop}")
    
    def move(self, pan_dir, tilt_dir, pan_speed=12, tilt_speed=10):
        """
        Simulate sending an XC Protocol move command.
        
        Args:
            pan_dir: 1=left, 2=right, 3=stop
            tilt_dir: 1=up, 2=down, 3=stop
            pan_speed: Speed value (1-16)
            tilt_speed: Speed value (1-16)
        """
        timestamp = time.time()
        
        # Parse direction names for human-readable logging
        pan_str = "LEFT" if pan_dir == 0x01 else "RIGHT" if pan_dir != 0x03 else "STOP"
        tilt_str = "UP" if tilt_dir == 0x01 else "DOWN" if tilt_dir != 0x03 else "STOP"
        
        # Build command description
        command = (
            f"[{timestamp:.3f}] XC PROTOCOL MOVE: "
            f"pan_dir={pan_dir}({pan_str}), "
            f"tilt_dir={tilt_dir}({tilt_str}), "
            f"pan_speed={pan_speed}, tilt_speed={tilt_speed}"
        )
        
        # Log the command
        self.command_log.append({
            'timestamp': timestamp,
            'command': command,
            'frame_num': None
        })
        
        print(f"    {command}")
        
        # Simulate encoder position changes based on pan/tilt direction
        if pan_dir != 0x03:  # Not stopping
            self.pan_command_count += 1
            
            time_step = max(0.05, timestamp - (self.command_log[-2]['timestamp'] if len(self.command_log) > 1 else timestamp))
            # Adjust speed to move approximately 38 steps per second at max speed
            movement_amount = int(time_step * pan_speed * 100)
            
            if pan_dir == 0x01:  # Left (negative direction from center)
                self.current_pan_encoder -= movement_amount
            elif pan_dir == 0x02:  # Right (positive direction from center)
                self.current_pan_encoder += movement_amount
        
        if tilt_dir != 0x03:  # Not stopping
            self.tilt_command_count += 1
            
            time_step = max(0.05, timestamp - (self.command_log[-2]['timestamp'] if len(self.command_log) > 1 else timestamp))
            movement_amount = int(time_step * tilt_speed * 100)
            
            if tilt_dir == 0x01:  # Up
                self.current_tilt_encoder -= movement_amount
            elif tilt_dir == 0x02:  # Down
                self.current_tilt_encoder += movement_amount
        
        # Clip to prevent going beyond endstops (protection)
        max_pan_range = abs(self.left_endstop - self.center_encoder) * 0.95
        if self.current_pan_encoder < self.center_encoder - max_pan_range:
            self.current_pan_encoder = int(self.center_encoder - max_pan_range)
        elif self.current_pan_encoder > self.center_encoder + max_pan_range:
            self.current_pan_encoder = int(self.center_encoder + max_pan_range)
        
        # Clip tilt to reasonable range
        if abs(self.current_tilt_encoder) > 2000:
            self.current_tilt_encoder = int(2000 * (1 if self.current_tilt_encoder > 0 else -1))
        
        return {
            'pan_encoder': self.current_pan_encoder,
            'tilt_encoder': self.current_tilt_encoder,
            'pan_commands': self.pan_command_count,
            'tilt_commands': self.tilt_command_count
        }
    
    def stop(self):
        """Simulate sending an XC Protocol stop command."""
        command = f"[{time.time():.3f}] XC PROTOCOL STOP: pan=stop, tilt=stop"
        self.command_log.append({
            'timestamp': time.time(),
            'command': command,
            'frame_num': None
        })
        print(f"    {command}")
    
    def get_encoder_position(self):
        """
        Return simulated encoder positions.
        
        Returns:
            dict with pan and tilt encoder values matching real camera format
        """
        return {
            'pan': self.current_pan_encoder,
            'tilt': self.current_tilt_encoder,
            'zoom': 0
        }
