"""Existing real hand drivers shared by hand-only and arm/hand entry points."""
import json
import socket
import time
import numpy as np

class WujiOutput:
    """Output driver for Wuji Hand via wujihandpy."""

    def __init__(self):
        import wujihandpy
        self.hand = wujihandpy.Hand()
        self.hand.write_joint_enabled(True)
        self.controller = self.hand.realtime_controller(
            enable_upstream=False,
            filter=wujihandpy.filter.LowPass(cutoff_freq=5.0),
        )
        time.sleep(0.5)

    def send(self, qpos, joint_names):
        self.controller.set_joint_target_position(qpos.reshape(5, 4))

    def close(self):
        self.hand.write_joint_enabled(False)


class ShadowTCPOutput:
    """Output driver for Shadow Hand via TCP socket to docker_ros_bridge."""

    def __init__(self, docker_ip="localhost", port=5555):
        self.docker_ip = docker_ip
        self.port = port
        self.sock = self._connect()

    def _connect(self):
        while True:
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.docker_ip, self.port))
                print(f"Connected to Shadow Hand ROS bridge at {self.docker_ip}:{self.port}")
                return s
            except ConnectionRefusedError:
                print(f"Cannot connect to {self.docker_ip}:{self.port}, retrying in 2s...")
                time.sleep(2)

    def send(self, qpos, joint_names):
        msg = json.dumps({
            "joint_names": joint_names,
            "positions": qpos.tolist(),
        }) + "\n"
        try:
            self.sock.sendall(msg.encode("utf-8"))
        except (BrokenPipeError, ConnectionResetError, OSError):
            print("Connection lost, reconnecting...")
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = self._connect()
            self.sock.sendall(msg.encode("utf-8"))

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass


class InspireSerialOutput:
    """Output driver for Inspire Hand via serial port.

    This follows the binary packet format used in `example/retar_tele.py`.
    The real Inspire hand expects 6 actuator commands in the order:
        pinky, ring, middle, index, thumb_bend, thumb_rotate

    The retargeted Inspire model contains mimic joints, so the teleop layer
    sends the 6 independent actuator joints only.
    """

    CHANNEL_ORDER = (
        "pinky",
        "ring",
        "middle",
        "index",
        "thumb_bend",
        "thumb_rotate",
    )

    CHANNEL_MAX_RAD = {
        "pinky": 1.47,
        "ring": 1.47,
        "middle": 1.47,
        "index": 1.47,
        "thumb_bend": 0.6,
        "thumb_rotate": 1.308,
    }

    # Align with vr_teleop: all channels are inverted on the real RH56DFX hand.
    CHANNEL_INVERT = {
        "pinky": True,
        "ring": True,
        "middle": True,
        "index": True,
        "thumb_bend": True,
        "thumb_rotate": True,
    }

    JOINT_NAME_TO_CHANNEL = {
        "pinky_proximal_joint": "pinky",
        "ring_proximal_joint": "ring",
        "middle_proximal_joint": "middle",
        "index_proximal_joint": "index",
        "thumb_proximal_pitch_joint": "thumb_bend",
        "thumb_proximal_yaw_joint": "thumb_rotate",
    }
    CHANNEL_TO_JOINT_NAME = {value: key for key, value in JOINT_NAME_TO_CHANNEL.items()}

    def __init__(self, device="/dev/ttyUSB0", baudrate=115200, timeout=0.1, hand_id=1):
        import serial

        self.device = device
        self.baudrate = baudrate
        self.timeout = timeout
        self.hand_id = hand_id
        self.serial_mod = serial
        self.min_send_interval = 0.015  # Match retar_tele.py (~66 Hz)
        self.last_send_time = 0.0
        self.ser = self._connect()

    def _connect(self):
        while True:
            try:
                ser = self.serial_mod.Serial(
                    self.device,
                    baudrate=self.baudrate,
                    timeout=self.timeout,
                    write_timeout=self.timeout,
                )
                print(f"Connected to Inspire Hand serial at {self.device} @ {self.baudrate} baud")
                return ser
            except self.serial_mod.SerialException as e:
                print(f"Cannot open {self.device} ({e}), retrying in 2s...")
                time.sleep(2)

    def _read_response(self):
        start_time = time.time()
        timeout = 0.1
        input_bytes = bytearray()
        while True:
            waiting = getattr(self.ser, "in_waiting", 0)
            if waiting:
                input_bytes += self.ser.read(waiting)
            if input_bytes or (time.time() - start_time) > timeout:
                break
            time.sleep(0.001)
        return bytes(input_bytes)

    @staticmethod
    def _map_range(x, in_min, in_max, out_min, out_max):
        x = max(min(x, in_max), in_min)
        return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min

    def _build_packet(self, actuator_values):
        output = bytearray()
        output.extend([0xEB, 0x90, self.hand_id, 0x0F, 0x12, 0xCE, 0x05])
        for angle in actuator_values:
            output.append(angle & 0xFF)
            output.append((angle >> 8) & 0xFF)
        check_num = sum(output[2:2 + 0x0F + 3])
        output.append(check_num & 0xFF)
        return output

    @staticmethod
    def _encode_angles(angles):
        # Keep the higher-level retarget semantics in 0~2000, and only convert
        # to the serial protocol's 0~1000 range at the transport boundary.
        if len(angles) != 6:
            raise ValueError(f"Inspire hand expects 6 channels, got {len(angles)}")
        return [int(np.clip(round(angle / 2.0), 0, 1000)) for angle in angles]

    def _qpos_to_actuators(self, qpos, joint_names):
        qpos = np.asarray(qpos, dtype=np.float64)
        joint_to_q = {name: float(val) for name, val in zip(joint_names, qpos)}
        mapped = []
        for channel_name in self.CHANNEL_ORDER:
            joint_name = self.CHANNEL_TO_JOINT_NAME[channel_name]
            val = joint_to_q.get(joint_name, 0.0)
            max_rad = self.CHANNEL_MAX_RAD[channel_name]
            norm = float(np.clip(val / max_rad, 0.0, 1.0))
            if self.CHANNEL_INVERT[channel_name]:
                norm = 1.0 - norm
            mapped.append(int(norm * 2000))
        return mapped

    def send(self, qpos, joint_names):
        packet = self._build_packet(self._encode_angles(self._qpos_to_actuators(qpos, joint_names)))
        elapsed = time.time() - self.last_send_time
        if elapsed < self.min_send_interval:
            time.sleep(self.min_send_interval - elapsed)
        try:
            self.ser.write(packet)
            self.ser.flush()
            self.last_send_time = time.time()
            self._read_response()
        except (self.serial_mod.SerialException, self.serial_mod.SerialTimeoutException, OSError):
            print("Inspire serial connection lost, reconnecting...")
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = self._connect()
            try:
                self.ser.write(packet)
                self.ser.flush()
                self.last_send_time = time.time()
                self._read_response()
            except (self.serial_mod.SerialException, self.serial_mod.SerialTimeoutException, OSError) as e:
                print(f"Inspire serial resend failed: {e}")

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass


