import socket
import struct
import threading
import time
import cv2
import torch
from ultralytics import YOLO

# ==========================================
# 1. CANON VISCA CONTROLLER CLASS
# ==========================================
class CanonViscaController:
    def __init__(self, camera_ip, port=52381):
        self.camera_ip = camera_ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.1)
        self.sequence_number = 1

    def _send_command(self, payload):
        header = b"\x01\x00" + struct.pack(">H", len(payload)) + struct.pack(">I", self.sequence_number)
        packet = header + payload
        self.sequence_number += 1
        try:
            self.sock.sendto(packet, (self.camera_ip, self.port))
        except Exception as e:
            print(f"VISCA Send Error: {e}")

    def move(self, pan_direction, tilt_direction, pan_speed=0x08, tilt_speed=0x08):
        payload = bytes([
            0x81, 0x01, 0x06, 0x01,
            int(pan_speed), int(tilt_speed),
            int(pan_direction), int(tilt_direction),
            0xFF
        ])
        self._send_command(payload)

    def stop(self):
        self.move(pan_direction=0x03, tilt_direction=0x03, pan_speed=0x00, tilt_speed=0x00)


# ==========================================
# 2. CAMERA & SETUP
# ==========================================
CAMERA_IP = "192.168.2.163"
# ... rest of your tracking script below ...


import socket
import struct


class CanonViscaControllerEncoderTest:

    def __init__(self, camera_ip, port=52381):
        self.camera_ip = camera_ip
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.settimeout(0.2)
        self.sequence_number = 1

        # Midpoint / Origin storage
        self.midpoint_pan = 0
        self.midpoint_tilt = 0

    def _send_packet(self, payload_type, payload):
        """Constructs VISCA-over-IP header and sends packet over UDP.

        Payload Types: b'\x01\x00' = Command, b'\x01\x10' = Inquiry
        """
        header = (
            payload_type
            + struct.pack(">H", len(payload))
            + struct.pack(">I", self.sequence_number)
        )
        packet = header + payload
        self.sequence_number += 1
        self.sock.sendto(packet, (self.camera_ip, self.port))

    def move(self, pan_direction, tilt_direction, pan_speed=0x08, tilt_speed=0x08):
        payload = bytes(
            [
                0x81,
                0x01,
                0x06,
                0x01,
                int(pan_speed),
                int(tilt_speed),
                int(pan_direction),
                int(tilt_direction),
                0xFF,
            ]
        )
        self._send_packet(b"\x01\x00", payload)

    def stop(self):
        self.move(
            pan_direction=0x03, tilt_direction=0x03, pan_speed=0x00, tilt_speed=0x00
        )

    def get_position(self):
        """Queries camera encoders and returns raw (pan, tilt) values."""
        inquiry_payload = b"\x81\x09\x06\x12\xFF"
        try:
            self._send_packet(b"\x01\x10", inquiry_payload)
            data, _ = self.sock.recvfrom(1024)

            # Response structure: Header (8 bytes) + Payload (11 bytes)
            # Payload format: 90 50 0p 0p 0p 0p 0t 0t 0t 0t FF
            if len(data) >= 19 and data[8] == 0x90 and data[9] == 0x50:
                payload = data[8:]

                # Extract pan nibbles (bytes 2, 3, 4, 5)
                pan = (
                    ((payload[2] & 0x0F) << 12)
                    | ((payload[3] & 0x0F) << 8)
                    | ((payload[4] & 0x0F) << 4)
                    | (payload[5] & 0x0F)
                )

                # Extract tilt nibbles (bytes 6, 7, 8, 9)
                tilt = (
                    ((payload[6] & 0x0F) << 12)
                    | ((payload[7] & 0x0F) << 8)
                    | ((payload[8] & 0x0F) << 4)
                    | (payload[9] & 0x0F)
                )

                # Convert from unsigned 16-bit to signed integer
                if pan > 0x7FFF:
                    pan -= 0x10000
                if tilt > 0x7FFF:
                    tilt -= 0x10000

                return pan, tilt
        except socket.timeout:
            print("VISCA Inquiry Timeout")
        except Exception as e:
            print(f"Position Inquiry Error: {e}")

        return None, None

    def set_midpoint(self):
        """Saves current physical camera location as the midpoint / origin (0, 0)."""
        pan, tilt = self.get_position()
        if pan is not None and tilt is not None:
            self.midpoint_pan = pan
            self.midpoint_tilt = tilt
            print(f"Midpoint set at Pan: {pan}, Tilt: {tilt}")

    def get_relative_position(self):
        """Returns offset in encoder steps relative to saved midpoint."""
        pan, tilt = self.get_position()
        if pan is not None and tilt is not None:
            rel_pan = pan - self.midpoint_pan
            rel_tilt = tilt - self.midpoint_tilt
            return rel_pan, rel_tilt
        return None, None