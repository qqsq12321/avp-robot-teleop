"""Piper differential IK based on VisionProTeleop's ALOHA approach."""

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .controller import TeleopController


def _tcp_jacobian(kinematics, q, tool, current):
    jacobian = np.empty((6, q.size))
    epsilon = 1e-5
    for index in range(q.size):
        probe = q.copy()
        probe[index] += epsilon
        pose = kinematics.forward_kinematics(probe) @ tool
        jacobian[:3, index] = (pose[:3, 3] - current[:3, 3]) / epsilon
        jacobian[3:, index] = Rotation.from_matrix(
            pose[:3, :3] @ current[:3, :3].T
        ).as_rotvec() / epsilon

    return jacobian


class DifferentialIKController(TeleopController):
    """Solve one bounded, damped Jacobian step instead of a full pose IK."""

    smooth_targets = True

    def _arm_command(self, requested_tcp, elapsed):
        tcp = requested_tcp
        kinematics = self.bus.kinematics
        q = self.last_q
        if np.any(q < kinematics.joint_min) or np.any(q > kinematics.joint_max):
            raise ValueError('Differential IK reference outside joint bounds')

        current = kinematics.forward_kinematics(q) @ self.mapper.tool
        error = np.r_[
            tcp[:3, 3] - current[:3, 3],
            Rotation.from_matrix(tcp[:3, :3] @ current[:3, :3].T).as_rotvec(),
        ]
        jacobian = _tcp_jacobian(kinematics, q, self.mapper.tool, current)

        # Bounds are the remaining travel to each joint's physical limits.
        lower = kinematics.joint_min - q
        upper = kinematics.joint_max - q
        weights = np.array([1., 1., 1., .3, .3, .3])
        matrix = np.vstack((weights[:, None] * jacobian, .03 * np.eye(q.size)))
        rhs = np.r_[weights * error, np.zeros_like(q)]
        result = lsq_linear(matrix, rhs, bounds=(lower, upper), method='bvls')
        if not result.success or not np.isfinite(result.x).all():
            return None, None
        command = np.clip(q + result.x, kinematics.joint_min, kinematics.joint_max)
        return command, result.x / elapsed if elapsed > 0 else np.zeros_like(q)


class FlangeTwistController(DifferentialIKController):
    """Track TCP translation and flange-axis twist with joint 6 assigned explicitly."""

    def __init__(self, *args, wrist_twist_axis=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.wrist_twist_axis = wrist_twist_axis

    def motion_diagnostics(self):
        if not hasattr(self, '_input_twist_axis'):
            return None
        return {
            'input_axis_in_robot_base': self._input_twist_axis.tolist(),
            'joint6_target_deg': float(np.rad2deg(self._joint6_target)),
            'projected_twist_deg': float(np.rad2deg(
                (self._twist_previous + np.pi) % (2 * np.pi) - np.pi
            )),
        }

    def start(self, frame):
        super().start(frame)
        flange = self.bus.kinematics.forward_kinematics(self.last_q)
        self._flange_axis = flange[:3, 2].copy()
        self._input_twist_axis = self._flange_axis
        if self.wrist_twist_axis is not None:
            axis_name = self.wrist_twist_axis
            direction = -1. if axis_name.startswith('-') else 1.
            index = 'xyz'.index(axis_name.lstrip('-'))
            wrist_axis = direction * self.mapper.wrist0[:3, index]
            self._input_twist_axis = self.mapper.axes @ wrist_axis
        self._twist_previous = 0.
        self._joint6_target = float(self.last_q[5])

    def _arm_command(self, requested_tcp, elapsed):
        kinematics = self.bus.kinematics
        q = self.last_q
        if np.any(q < kinematics.joint_min) or np.any(q > kinematics.joint_max):
            raise ValueError('Differential IK reference outside joint bounds')

        # Decompose the mapped relative rotation about the selected input axis at
        # alignment. The perpendicular swing is omitted from the target.
        relative = requested_tcp[:3, :3] @ self.mapper.tcp0[:3, :3].T
        quat = Rotation.from_matrix(relative).as_quat()
        along = np.dot(quat[:3], self._input_twist_axis)
        if np.hypot(quat[3], along) > 1e-8:
            twist = 2 * np.arctan2(along, quat[3])
            change = (twist - self._twist_previous + np.pi) % (2 * np.pi) - np.pi
            self._twist_previous = twist
            # Discard excess travel at the limit so reversing the wrist
            # immediately lets joint 6 move back into range.
            self._joint6_target = np.clip(self._joint6_target + change,
                                         kinematics.joint_min[5], kinematics.joint_max[5])

        tcp = requested_tcp
        command = q.copy()
        command[5] = self._joint6_target

        # Evaluate the exact TCP displacement caused by the proposed joint 6
        # motion before asking the other five joints to compensate.
        flange = kinematics.forward_kinematics(command)
        current = flange @ self.mapper.tool
        axis = flange[:3, 2]
        cross = np.cross(axis, self._flange_axis)
        sine = np.linalg.norm(cross)
        cosine = np.dot(axis, self._flange_axis)
        axis_error = (cross * (np.arctan2(sine, cosine) / sine)
                      if sine > 1e-8 else np.zeros(3))

        jacobian = _tcp_jacobian(kinematics, command, self.mapper.tool, current)[:, :5]
        # Remove rotation about the flange axis from the five-joint task.
        jacobian[3:] = (np.eye(3) - np.outer(axis, axis)) @ jacobian[3:]
        matrix = np.vstack((jacobian[:3], .3 * jacobian[3:], .03 * np.eye(5)))
        rhs = np.r_[tcp[:3, 3] - current[:3, 3], .3 * axis_error, np.zeros(5)]
        lower = kinematics.joint_min[:5] - q[:5]
        upper = kinematics.joint_max[:5] - q[:5]
        result = lsq_linear(matrix, rhs, bounds=(lower, upper), method='bvls')
        if not result.success or not np.isfinite(result.x).all():
            return None, None
        command[:5] = np.clip(q[:5] + result.x, kinematics.joint_min[:5], kinematics.joint_max[:5])
        return command, (command - q) / elapsed if elapsed > 0 else np.zeros_like(q)
