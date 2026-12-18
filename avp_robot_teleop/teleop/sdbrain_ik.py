"""Full-pose URDF IK matching the sdbrain Quest objective (CasADi/IPOPT).

The SE(3) logarithm is expressed in CasADi so a regular Pinocchio installation
can be used as well as one with optional CasADi bindings.
"""
import numpy as np

try:
    import casadi as ca
except ImportError as exc:
    raise ImportError('sdbrain IK requires CasADi; pip install "casadi>=3.6,<4"') from exc

from .controller import TeleopController


def _quaternion(ca, rotation):
    """Stable rotation matrix -> scalar-first shortest-arc quaternion."""
    r = rotation
    trace = ca.trace(r)

    def positive_s(value):
        return 2 * ca.sqrt(ca.fmax(value, 1e-16))

    s = positive_s(1 + trace)
    w = ca.vertcat(s / 4, (r[2, 1] - r[1, 2]) / s,
                   (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    s = positive_s(1 + r[0, 0] - r[1, 1] - r[2, 2])
    x = ca.vertcat((r[2, 1] - r[1, 2]) / s, s / 4,
                   (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
    s = positive_s(1 - r[0, 0] + r[1, 1] - r[2, 2])
    y = ca.vertcat((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                   s / 4, (r[1, 2] + r[2, 1]) / s)
    s = positive_s(1 - r[0, 0] - r[1, 1] + r[2, 2])
    z = ca.vertcat((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                   (r[1, 2] + r[2, 1]) / s, s / 4)
    largest = ca.if_else(
        ca.logic_and(r[0, 0] >= r[1, 1], r[0, 0] >= r[2, 2]),
        x, ca.if_else(r[1, 1] >= r[2, 2], y, z))
    q = ca.if_else(trace > 0, w, largest)
    return ca.if_else(q[0] >= 0, q, -q)


def log6(ca, rotation, position):
    """Same linear/angular SE(3) logarithm convention as Pinocchio log6."""
    quat = _quaternion(ca, rotation)
    sine = ca.sqrt(ca.dot(quat[1:], quat[1:]) + 1e-24)
    theta = 2 * ca.atan2(sine, quat[0])
    omega = quat[1:] * theta / sine
    theta2 = theta * theta
    # Inverse left Jacobian of SO(3), with series at zero rotation.
    coefficient = ca.if_else(
        theta2 < 1e-6, 1 / 12 + theta2 / 720,
        (1 - theta * quat[0] / (2 * sine)) / theta2)
    cross = ca.cross(omega, position)
    rho = position - .5 * cross + coefficient * ca.cross(omega, cross)
    return ca.vertcat(rho, omega)


class SdbrainPoseIK:
    def __init__(self, kinematics, tool):
        self.opti = ca.Opti()
        self.q = self.opti.variable(6)
        self.target = self.opti.parameter(4, 4)
        transform = ca.SX.eye(4)
        symbolic_q = ca.SX.sym('q', 6)
        symbolic_target = ca.SX.sym('target', 4, 4)
        for placement, angle in zip(kinematics.joint_placements, ca.vertsplit(symbolic_q)):
            c, s = ca.cos(angle), ca.sin(angle)
            hinge = ca.vertcat(ca.horzcat(c, -s, 0, 0), ca.horzcat(s, c, 0, 0),
                               ca.horzcat(0, 0, 1, 0), ca.horzcat(0, 0, 0, 1))
            transform = transform @ ca.DM(placement) @ hinge
        transform = transform @ ca.DM(tool)
        rotation = transform[:3, :3].T @ symbolic_target[:3, :3]
        position = transform[:3, :3].T @ (symbolic_target[:3, 3] - transform[:3, 3])
        self.error = ca.Function('pose_error', [symbolic_q, symbolic_target],
                                 [log6(ca, rotation, position)])
        error = self.error(self.q, self.target)
        cost = 20 * (ca.sumsqr(error[:3]) + ca.sumsqr(.1 * error[3:])) + .01 * ca.sumsqr(self.q)
        self.opti.subject_to(self.opti.bounded(kinematics.joint_min, self.q, kinematics.joint_max))
        self.opti.minimize(cost)
        self.opti.solver('ipopt', {'ipopt': {'print_level': 0, 'max_iter': 50, 'tol': 1e-4},
                                  'print_time': False})
        self.kinematics = kinematics
        # Load IPOPT and initialize its internal buffers before tracking starts.
        # This solves a local numerical target only; it sends no robot command.
        seed = (kinematics.joint_min + kinematics.joint_max) / 2
        self.solve(kinematics.forward_kinematics(seed) @ tool, seed)

    def solve(self, target, seed):
        self.opti.set_initial(self.q, seed)
        self.opti.set_value(self.target, target)
        try:
            sol = self.opti.solve_limited()
            if not sol.stats().get('success', False):
                return None
            q = np.asarray(sol.value(self.q), dtype=float).reshape(-1)
            if q.shape != (6,) or not np.isfinite(q).all():
                return None
            if (np.any(q < self.kinematics.joint_min - 1e-6)
                    or np.any(q > self.kinematics.joint_max + 1e-6)):
                return None
            return np.clip(q, self.kinematics.joint_min, self.kinematics.joint_max)
        except RuntimeError:
            return None


class SdbrainIKController(TeleopController):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.solver = SdbrainPoseIK(self.bus.kinematics, self.mapper.tool)

    def _arm_command(self, requested_tcp, elapsed):
        command = self.solver.solve(requested_tcp, self.last_q)
        if command is None:
            return None, None
        try:
            self.bus.kinematics.require_joint_limits(command, context='sdbrain IK')
        except ValueError:
            return None, None
        velocity = (command - self.last_q) / elapsed if elapsed > 0 else np.zeros(6)
        return command, velocity
