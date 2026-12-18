"""One SDK owner for Piper arm and native gripper. Construction has no I/O."""
import time
import numpy as np
from .piper_kinematics import PiperKinematics


class PiperBackend:
    def __init__(self, can_name='can_right', dry_run=True, move_speed=50,
                 feedback_timeout_s=.2, gripper_max_m=.07, gripper_effort=500,
                 initial_joints_deg=(0, 60, -60, 0, 30, 0), interface_factory=None, kinematics=None):
        self.dry_run = bool(dry_run)
        self.can_name = can_name
        self.speed = int(move_speed)
        if not 1 <= self.speed <= 100:
            raise ValueError('move_speed must be 1..100')
        self.feedback_timeout = float(feedback_timeout_s)
        self.gripper_max = float(gripper_max_m)
        self.effort = int(gripper_effort)
        if self.feedback_timeout <= 0 or not 0 < self.gripper_max <= .1 or self.effort < 0:
            raise ValueError('Invalid Piper parameters')
        self.kinematics = kinematics if kinematics is not None else PiperKinematics()
        self.interface = None
        self._factory = interface_factory
        # Virtual feedback only: keep the wrist away from q5=0 singularity.
        # Real mode always reads measured joints; this pose is never sent on start.
        self._q = np.deg2rad(initial_joints_deg)
        self.gripper_width_m = None
        self.last_arm_command_rad = None
        self._feedback_stamp = None
        self._feedback_changed = None
        self._gripper_stamp = self._gripper_changed = None
        self._enabled = False

    def connect(self):
        if self.dry_run:
            return
        if self._factory is None:
            from piper_sdk import C_PiperInterface
            self._factory = C_PiperInterface
        self.interface = self._factory(can_name=self.can_name, can_auto_init=True)
        self.interface.ConnectPort()

    def get_joint_position(self):
        if self.dry_run:
            return self._q.copy()
        if self.interface is None:
            return None
        msg = self.interface.GetArmJointMsgs()
        stamp = getattr(msg, 'time_stamp', None)
        now = time.monotonic()
        if stamp is None or not np.isfinite(stamp) or stamp <= 0:
            return None
        if stamp != self._feedback_stamp:
            self._feedback_stamp, self._feedback_changed = stamp, now
        if now - self._feedback_changed > self.feedback_timeout:
            return None
        j = msg.joint_state
        q = np.deg2rad([getattr(j, f'joint_{i}') / 1000 for i in range(1, 7)])
        return q if q.shape == (6,) and np.isfinite(q).all() else None

    def enable(self):
        if not self.dry_run:
            if self.get_joint_position() is None:
                raise RuntimeError('No fresh Piper joint feedback')
            self.interface.EnableArm(7, 0x02)
            self.interface.MotionCtrl_2(0x01, 0x01, self.speed, 0x00)
        self._enabled = True

    def move_to_start(self, safe_start_joints_deg, timeout_s=30., tolerance_deg=.5,
                      feedback_wait_s=5., poll_interval_s=.05, cancelled=None):
        """MoveJ to a configured posture and require measured arrival before returning.

        Dry-run only changes virtual joints. Timeout/feedback loss abort startup;
        a measured hold is attempted, never continuing with a failed home move.
        """
        goal = np.deg2rad(np.asarray(safe_start_joints_deg, dtype=float))
        if goal.shape != (6,) or not np.isfinite(goal).all():
            raise ValueError('safe_start_joints_deg must contain six finite angles')
        if np.any(goal < self.kinematics.joint_min) or np.any(goal > self.kinematics.joint_max):
            raise ValueError('Startup posture exceeds Piper joint limits')
        settings = np.asarray([timeout_s, tolerance_deg, feedback_wait_s, poll_interval_s], dtype=float)
        if not np.isfinite(settings).all() or np.any(settings <= 0):
            raise ValueError('Startup timeouts and tolerance must be finite and positive')
        try:
            deadline = time.monotonic() + feedback_wait_s
            while self.get_joint_position() is None:
                if cancelled and cancelled():
                    raise KeyboardInterrupt
                if time.monotonic() >= deadline:
                    raise RuntimeError('Startup timed out waiting for fresh joint feedback')
                time.sleep(poll_interval_s)
            if cancelled and cancelled():
                raise KeyboardInterrupt
            self.enable()
            self.send_arm(goal)
            deadline = time.monotonic() + timeout_s
            while True:
                if cancelled and cancelled():
                    raise KeyboardInterrupt
                current = self.get_joint_position()
                if current is None:
                    raise RuntimeError('Joint feedback lost during startup move')
                if np.all(np.abs(current - goal) <= np.deg2rad(tolerance_deg)):
                    return
                if time.monotonic() >= deadline:
                    raise RuntimeError('Startup move timed out before reaching preset posture')
                time.sleep(poll_interval_s)
        except BaseException:
            self.hold()
            raise

    def send_arm(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Expected finite six-joint target')
        k = self.kinematics
        k.require_joint_limits(q, context='arm command')
        if self.dry_run:
            self._q = q.copy()
            return
        if not self._enabled:
            raise RuntimeError('Piper is not enabled')
        # JointCtrl accepts integer millidegrees. Keep the rounded wire value
        # within the same software bounds, including at a fractional endpoint.
        lower = np.ceil(np.rad2deg(k.joint_min) * 1000).astype(int)
        upper = np.floor(np.rad2deg(k.joint_max) * 1000).astype(int)
        wire = np.clip(np.rint(np.rad2deg(q) * 1000).astype(int), lower, upper)
        self.interface.MotionCtrl_2(0x01, 0x01, self.speed, 0x00)
        self.interface.JointCtrl(*[int(value) for value in wire])
        self.last_arm_command_rad = np.deg2rad(wire / 1000.)

    def send_gripper(self, width_m):
        if not np.isfinite(width_m) or not 0 <= width_m <= self.gripper_max:
            raise ValueError('Gripper aperture outside calibrated range')
        if not self.dry_run:
            if not self._enabled:
                raise RuntimeError('Piper is not enabled')
            self.interface.GripperCtrl(int(round(width_m * 1e6)), self.effort, 0x01, 0)
        self.gripper_width_m = float(width_m)

    def get_gripper_feedback(self):
        msg = self.interface.GetArmGripperMsgs()
        stamp = getattr(msg, 'time_stamp', None)
        now = time.monotonic()
        if stamp is None or not np.isfinite(stamp) or stamp <= 0:
            return None
        if self._gripper_stamp != stamp:
            self._gripper_stamp, self._gripper_changed = stamp, now
        width_m = float(msg.gripper_state.grippers_angle) / 1e6
        if now - self._gripper_changed > self.feedback_timeout or not 0 <= width_m <= self.gripper_max:
            return None
        return self._gripper_changed, width_m

    def hold(self):
        """Replace the MoveJ destination with measured joints; do not disable gravity support.

        This is a commanded hold, not a certified emergency stop. Test braking
        on the actual firmware; physical emergency stop remains independent.
        """
        if self.dry_run or not self._enabled:
            return
        q = self.get_joint_position()
        if q is None:
            raise RuntimeError('Cannot command hold without fresh feedback; use hardware stop')
        # Measured joints can overshoot a model limit. Command the nearest
        # valid joint position while keeping the IK/command bounds intact.
        self.send_arm(np.clip(q, self.kinematics.joint_min, self.kinematics.joint_max))

    def close(self):
        if self.interface is not None:
            try:
                self.hold()
            finally:
                self.interface.DisconnectPort()
                self.interface = None
                self._enabled = False
