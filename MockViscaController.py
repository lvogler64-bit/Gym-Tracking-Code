"""
MockVISCAController.py
======================
Simple mock VISCA controller for hardware-independent testing.

Simulates VISCA behavior without requiring physical camera hardware.
Allows test scripts to verify tracking logic with mocked commands.
"""

import time


class MockViscaController:
    """
    Mock VISCA controller that simulates camera behavior without hardware.
    
    Tracks simulated pan/tilt commands and encoder positions for testing.
    Provides the same interface as CanonViscaController for easy swapping.
    
    Attributes:
        command_log: List of all commands sent to the "camera"
        current_pan_encoder: Simulated horizontal encoder position
        current_tilt_encoder: Simulated vertical encoder position
        pan_command_count: Count of pan commands received
        tilt_command_count: Count of tilt commands received
    """
    
    def __init__(self, camera_ip="192.168.2.163"):
        """Initialize mock controller with optional camera IP for logging."""
        self.camera_ip = camera_ip
        self.command_log = []
        
        # Simulated encoder positions (start at center)
        self.current_pan_encoder = 0
        self.current_tilt_encoder = 0
        
        # Command counters
        self.pan_command_count = 0
        self.tilt_command_count = 0
        
        print(f"[MOCK VISCA] Initialized for camera: {camera_ip}")
    
    def move(self, pan_dir, tilt_dir, pan_speed=0x08, tilt_speed=0x08, frame_num=None):
        """
        Simulate sending a VISCA move command.
        
        Args:
            pan_dir: 1=left, 2=right, 3=stop
            tilt_dir: 1=up, 2=down, 3=stop
            pan_speed: Speed value (0-32)
            tilt_speed: Speed value (0-32)
            frame_num: Optional frame number for logging correlation
        """
        timestamp = time.time()
        
        # Parse direction names for human-readable logging
        pan_str = "LEFT" if pan_dir == 0x01 else "RIGHT" if pan_dir != 0x03 else "STOP"
        tilt_str = "UP" if tilt_dir == 0x01 else "DOWN" if tilt_dir != 0x03 else "STOP"
        
        # Build command description
        command = (
            f"[{timestamp:.3f}] VISCA MOVE: "
            f"pan_dir={pan_dir}({pan_str}), "
            f"tilt_dir={tilt_dir}({tilt_str}), "
            f"pan_speed=0x{pan_speed:X}, tilt_speed=0x{tilt_speed:X}"
        )
        
        # Log the command
        self.command_log.append({
            'timestamp': timestamp,
            'command': command,
            'frame_num': frame_num
        })
        
        print(f"    {command}")
        
        # Simulate encoder position changes based on pan/tilt direction
        if pan_dir != 0x03:  # Not stopping
            self.pan_command_count += 1
            
            time_step = max(0.01, timestamp - (self.command_log[-2]['timestamp'] if len(self.command_log) > 1 else timestamp))
            movement_amount = int(time_step * pan_speed * 5)
            
            if pan_dir == 0x01:  # Left
                self.current_pan_encoder -= movement_amount
            elif pan_dir == 0x02:  # Right
                self.current_pan_encoder += movement_amount
        
        if tilt_dir != 0x03:  # Not stopping
            self.tilt_command_count += 1
            
            time_step = max(0.01, timestamp - (self.command_log[-2]['timestamp'] if len(self.command_log) > 1 else timestamp))
            movement_amount = int(time_step * tilt_speed * 5)
            
            if tilt_dir == 0x01:  # Up
                self.current_tilt_encoder -= movement_amount
            elif tilt_dir == 0x02:  # Down
                self.current_tilt_encoder += movement_amount
        
        return {
            'pan_encoder': self.current_pan_encoder,
            'tilt_encoder': self.current_tilt_encoder,
            'pan_commands': self.pan_command_count,
            'tilt_commands': self.tilt_command_count
        }
    
    def stop(self):
        """Simulate sending a VISCA stop command."""
        command = f"[{time.time():.3f}] VISCA STOP: pan=0x00, tilt=0x00"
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
            dict with pan and tilt encoder values
        """
        return {
            'pan': self.current_pan_encoder,
            'tilt': self.current_tilt_encoder
        }
