"""Piper modified-DH FK/IK, ported from local OpenTeach piper_arm.py.

Copyright (c) 2024 Aadhithya Iyer. MIT; see OPENTEACH_LICENSE.
Validate against the installed arm/SDK before deployment.
"""
import math
import os

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


# ── Piper modified-DH (Craig) parameters, from piper_sdk C_PiperForwardKinematics ──
# dh_is_offset == 0x01 (the SDK default). Units converted to meters / radians.
# DH convention (Craig / modified DH): T_i = Rx(alpha) Tx(a) Rz(theta) Tz(d).
_PIPER_DH = dict(
    a=[0.0, 0.0, 0.28503, -0.02198, 0.0, 0.0],                              # m
    alpha=[0.0, -math.pi / 2, 0.0, math.pi / 2, -math.pi / 2, math.pi / 2],  # rad
    theta_offset=[0.0, math.radians(-172.22), math.radians(-102.78), 0.0, 0.0, 0.0],  # rad
    d=[0.123, 0.0, 0.0, 0.25075, 0.0, 0.091],                               # m
)

# Joint limits (rad) from the piper_sdk JointCtrl docstring.
_PIPER_JOINT_LIMITS_RAD = np.array([
    [-2.6179, 2.6179],    # j1: +-150 deg
    [0.0, 3.14],          # j2: [0, 180] deg
    [-2.967, 0.0],        # j3: [-170, 0] deg
    [-1.745, 1.745],      # j4: +-100 deg
    [-1.22, 1.22],        # j5: +-70 deg
    [-2.09439, 2.09439],  # j6: +-120 deg
])


class PiperKinematics:
    """FK + IK for the Piper arm, matching the SDK's own DH model exactly."""

    def __init__(self):
        self.a = _PIPER_DH["a"]
        self.alpha = _PIPER_DH["alpha"]
        self.theta_offset = _PIPER_DH["theta_offset"]
        self.d = _PIPER_DH["d"]
        self.joint_min = _PIPER_JOINT_LIMITS_RAD[:, 0]
        self.joint_max = _PIPER_JOINT_LIMITS_RAD[:, 1]

    def require_joint_limits(self, q, *, context):
        outside = (q < self.joint_min) | (q > self.joint_max)
        if np.any(outside):
            details = ', '.join(
                f'J{index + 1}={np.rad2deg(q[index]):.4f}° '
                f'(allowed {np.rad2deg(self.joint_min[index]):.4f}° '
                f'to {np.rad2deg(self.joint_max[index]):.4f}°)'
                for index in np.flatnonzero(outside)
            )
            raise ValueError(f'Piper {context} outside joint limits: {details}')

    def forward_kinematics(self, q):
        """Modified-DH FK, returns 4x4 homogeneous matrix (base -> flange)."""
        q = np.asarray(q, dtype=np.float64)
        T = np.eye(4)
        for i in range(6):
            theta = q[i] + self.theta_offset[i]
            ca = math.cos(self.alpha[i])
            sa = math.sin(self.alpha[i])
            ct = math.cos(theta)
            st = math.sin(theta)
            a = self.a[i]
            d = self.d[i]
            Ti = np.array([
                [ct, -st, 0.0, a],
                [st * ca, ct * ca, -sa, -sa * d],
                [st * sa, ct * sa, ca, ca * d],
                [0.0, 0.0, 0.0, 1.0],
            ])
            T = T @ Ti
        return T

    def cartesian_pose(self, q):
        """FK -> [x, y, z (m), qx, qy, qz, qw] (scipy quaternion)."""
        T = self.forward_kinematics(q)
        pos = T[:3, 3]
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()  # [qx, qy, qz, qw]
        return np.concatenate([pos, quat])

    def solve_ik(self, cart_pose, seed=None):
        """6-DOF IK.  cart_pose = [x,y,z(m), qx,qy,qz,qw]; returns q (rad)."""
        target_pos = np.asarray(cart_pose[:3], dtype=np.float64)
        target_quat = np.asarray(cart_pose[3:7], dtype=np.float64)
        n = float(np.linalg.norm(target_quat))
        if n > 0:
            target_quat = target_quat / n
        R_target = Rotation.from_quat(target_quat).as_matrix()

        if seed is None:
            seed = np.zeros(6)
        seed = np.asarray(seed, dtype=np.float64)
        seed = np.clip(seed, self.joint_min + 1e-4, self.joint_max - 1e-4)

        w_rot = float(os.environ.get("ANYDEX_PIPER_IK_ROT_WEIGHT", "0.5"))
        maxiter = int(os.environ.get("ANYDEX_PIPER_IK_MAXITER", "200"))
        lo = self.joint_min + 1e-4
        hi = self.joint_max - 1e-4

        def cost(q):
            T = self.forward_kinematics(q)
            pos_err = T[:3, 3] - target_pos
            R_rel = R_target.T @ T[:3, :3]
            ang = float(np.linalg.norm(Rotation.from_matrix(R_rel).as_rotvec()))
            return float(np.sum(pos_err ** 2)) + w_rot * w_rot * (ang ** 2)

        # Multiple seeds to escape local minima; primary = current joints.
        candidates = [seed]
        candidates.append(np.clip(
            seed + 0.3 * np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), lo, hi))
        candidates.append(np.clip(
            np.array([0.0, 0.8, -1.6, 0.0, 0.0, 0.0]), lo, hi))

        bounds = list(zip(self.joint_min, self.joint_max))
        best_q, best_cost = seed, float("inf")
        for x0 in candidates:
            res = minimize(cost, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": maxiter, "ftol": 1e-12})
            q_sol = np.clip(res.x, self.joint_min, self.joint_max)
            c = cost(q_sol)
            if c < best_cost:
                best_q, best_cost = q_sol, c
                if best_cost < 1e-8:
                    break
        return best_q

