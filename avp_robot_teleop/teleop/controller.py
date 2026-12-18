"""Arm/hand state machine; all device sends happen on the controller thread."""
from abc import ABC, abstractmethod
import time
import numpy as np
from .cartesian import ArmMapper, smooth_tcp


class TeleopController(ABC):
    smooth_targets = False

    def __init__(self, config, bus, retargeter, hand_output, clock=time.monotonic):
        self.config, self.bus = config, bus
        self.retargeter, self.hand_output = retargeter, hand_output
        self.clock = clock
        self.side = config['input']['hand_side']
        mapping = config['arm']['mapping']
        self.mapper = ArmMapper(mapping['axes'], config['tool']['flange_to_tcp'],
                                mapping.get('position_scale', .25), mapping.get('rotation_scale', 1.))
        self.last_command_tcp = None
        self.last_ik_target_tcp = None
        self.smoothing = config['arm'].get('smoothing', {})
        self.last_pose_time = None
        self.state, self.reason = 'waiting', 'Press s to align and follow'
        self.last_q = self.last_time = self.last_sequence = None
        self.velocity = np.zeros_like(bus.kinematics.joint_min)
        optimizer = retargeter.optimizer
        self.indices = np.asarray(optimizer.independent_indices, dtype=int)
        names = optimizer.robot.dof_joint_names
        self.names = [names[i] for i in self.indices]

    def _fresh(self, frame, now):
        return frame is not None and frame.fresh(now, self.config['runtime']['tracking_timeout_s'], self.side)

    def _tracking_issue(self, frame, now):
        if frame is None:
            return 'no AVP frame available'
        return frame.freshness_issue(now, self.config['runtime']['tracking_timeout_s'], self.side)

    def start(self, frame):
        if self.state == 'fault':
            raise RuntimeError('Restart application after a hardware fault')
        issue = self._tracking_issue(frame, self.clock())
        if issue is not None:
            raise ValueError(f'Cannot align: {issue}')
        q = self.bus.get_joint_position()
        if q is None:
            raise ValueError('Cannot align without fresh robot feedback')
        kinematics = self.bus.kinematics
        flange = kinematics.forward_kinematics(q)
        self.mapper.reset(frame.wrist_poses[self.side], flange)
        self.bus.enable()
        self.retargeter.reset()
        # Anchor the pose to measured feedback; seed IK inside its joint bounds.
        self.last_q = np.clip(q, kinematics.joint_min, kinematics.joint_max)
        self.velocity = np.zeros_like(q)
        self.last_time = self.clock()
        self.last_sequence = None
        self.last_command_tcp = self.mapper.tcp0.copy()
        self.last_ik_target_tcp = self.mapper.tcp0.copy()
        self.last_pose_time = self.last_time
        self.state, self.reason = 'following', 'Aligned'

    def pause(self, reason='Paused by operator'):
        following = self.state == 'following'
        self.state, self.reason = 'paused', reason
        self.velocity[:] = 0
        if following:
            try:
                self.bus.hold()
            except Exception as exc:
                self.state, self.reason = 'fault', f'Hold failed: {exc} (pause trigger: {reason})'

    @abstractmethod
    def _arm_command(self, requested_tcp, elapsed):
        """Return the next joint position and velocity targets."""

    def step(self, frame):
        now = self.clock()
        if self.state != 'following':
            return False
        try:
            issue = self._tracking_issue(frame, now)
            if issue is not None:
                raise ValueError(f'{issue}; re-align to resume')
            q_real = self.bus.get_joint_position()
            if q_real is None:
                raise ValueError('Robot feedback stale')
            if frame.sequence == self.last_sequence:
                return False
            requested_tcp = self.mapper.target_tcp(frame.wrist_poses[self.side])
            elapsed = now - self.last_pose_time
            ik_target = requested_tcp
            if self.smooth_targets:
                ik_target = smooth_tcp(
                    self.last_ik_target_tcp, requested_tcp, elapsed,
                    self.smoothing['position_tau_s'], self.smoothing['rotation_tau_s'],
                )
            command, velocity = self._arm_command(ik_target, elapsed)
            if command is None:
                self.reason = 'IK rejected target; holding last valid arm command'
                return False
            if self.reason.startswith('IK rejected'):
                self.reason = 'Tracking'
            k = self.bus.kinematics
            commanded_tcp = k.forward_kinematics(command) @ self.mapper.tool
            hand_q = self.retargeter.retarget(frame.landmarks[self.side], timestamp_s=frame.received_at)
            if not np.isfinite(hand_q).all():
                raise ValueError('Invalid retargeted hand target')
            # Solving the hand may also be slow. Recheck before any device send.
            issue = self._tracking_issue(frame, self.clock())
            if issue is not None:
                raise ValueError(f'Tracking expired during solve: {issue}')
            feedback = self.bus.get_joint_position()
            if feedback is None:
                raise ValueError('Robot feedback expired during solve')
            self.bus.send_arm(command)
            self.last_q, self.velocity = command.copy(), velocity
            self.hand_output.send(np.asarray(hand_q)[self.indices], self.names)
            self.last_command_tcp = commanded_tcp
            self.last_ik_target_tcp = ik_target
            self.last_pose_time = now
            self.last_time, self.last_sequence = self.clock(), frame.sequence
            return True
        except ValueError as exc:
            self.pause(str(exc))
            return False
        except Exception as exc:
            self.pause(f'Hardware/control error: {exc}')
            self.state = 'fault'
            return False
