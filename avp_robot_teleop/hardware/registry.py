"""Explicit hand output registry. Drivers consume independently named joints."""
import numpy as np


class DryRunHand:
    def __init__(self):
        self.last_command = None

    def send(self, qpos, joint_names):
        q = np.asarray(qpos, dtype=float)
        if q.shape != (len(joint_names),) or not np.isfinite(q).all():
            raise ValueError('Invalid hand target')
        self.last_command = (q.copy(), list(joint_names))

    def close(self):
        pass


class PiperGripperOutput:
    def __init__(self, bus, joint_name='left_finger_joint', opening_scale=2., opening_offset_m=0.):
        self.bus = bus
        self.joint_name = joint_name
        self.scale = float(opening_scale)
        self.offset = float(opening_offset_m)
        if not np.isfinite([self.scale, self.offset]).all() or self.scale <= 0:
            raise ValueError('Invalid gripper actuator mapping')

    def send(self, qpos, joint_names):
        if len(set(joint_names)) != len(joint_names) or len(qpos) != len(joint_names):
            raise ValueError('Invalid named hand target')
        positions = dict(zip(joint_names, qpos))
        self.bus.send_gripper(float(positions[self.joint_name]) * self.scale + self.offset)

    def close(self):
        pass  # bus ownership belongs to the application


HAND_OUTPUTS = {'piper_gripper': PiperGripperOutput}


def register_hand_output(name, factory):
    if name in HAND_OUTPUTS:
        raise ValueError(f'Output already registered: {name}')
    HAND_OUTPUTS[name] = factory


def create_hand_output(config, bus, dry_run, *, joint_names=None):
    cfg = dict(config)
    kind = cfg.pop('type')
    cfg.pop('transport', None)
    if kind == 'retarget_only':
        if not dry_run:
            raise ValueError('URDF-mapped hands require a hardware output driver in real mode')
        return DryRunHand()
    if kind == 'piper_gripper':
        return PiperGripperOutput(bus, **cfg)
    if kind not in {'inspire_serial', 'shadow_tcp', 'wuji'} and kind not in HAND_OUTPUTS:
        raise ValueError(f'Unknown hand output: {kind}')
    if dry_run:
        return DryRunHand()
    if kind in HAND_OUTPUTS:
        return HAND_OUTPUTS[kind](**cfg)
    from .hand_outputs import InspireSerialOutput, ShadowTCPOutput, WujiOutput
    # Combined control must fail promptly: legacy hand-only reconnect loops can
    # otherwise block the arm watchdog indefinitely.
    if kind == 'inspire_serial':
        expected_joints = InspireSerialOutput.JOINT_NAME_TO_CHANNEL.keys()
        if joint_names is not None and (len(joint_names) != len(expected_joints)
                                        or set(joint_names) != expected_joints):
            raise ValueError('Inspire serial output requires the six independent Inspire joints')

        class InspireFailFast(InspireSerialOutput):
            def __init__(self, *, channel_invert=None, **options):
                if channel_invert is not None:
                    if (not isinstance(channel_invert, dict)
                            or set(channel_invert) - set(self.CHANNEL_ORDER)
                            or any(not isinstance(value, bool) for value in channel_invert.values())):
                        raise ValueError('Inspire channel_invert requires known channels and boolean values')
                    self.CHANNEL_INVERT = {**self.CHANNEL_INVERT, **channel_invert}
                super().__init__(**options)

            def _connect(self):
                return self.serial_mod.Serial(self.device, baudrate=self.baudrate,
                                              timeout=self.timeout, write_timeout=self.timeout)

            def send(self, qpos, joint_names):
                angles = self._encode_angles(self._qpos_to_actuators(qpos, joint_names))
                packet = self._build_packet(angles)
                if self.ser.write(packet) != len(packet):
                    raise OSError('Incomplete Inspire serial write')
                self.last_capture_command = angles
        return InspireFailFast(**cfg)
    if kind == 'shadow_tcp':
        class ShadowFailFast(ShadowTCPOutput):
            def _connect(self):
                import socket
                return socket.create_connection((self.docker_ip, self.port), timeout=.1)

            def send(self, qpos, joint_names):
                import json
                message = json.dumps({'joint_names': joint_names, 'positions': np.asarray(qpos).tolist()}) + '\n'
                self.sock.sendall(message.encode())
        return ShadowFailFast(**cfg)
    return WujiOutput(**cfg)
