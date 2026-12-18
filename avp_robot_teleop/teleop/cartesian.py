"""Rigid transforms, relative TCP mapping and pose smoothing."""
import numpy as np
from scipy.spatial.transform import Rotation


def transform(value):
    value = np.asarray(value, dtype=float).squeeze()
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('Expected finite 4x4 transform')
    if (not np.allclose(value[3], [0, 0, 0, 1], atol=1e-5)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-3)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-3)):
        raise ValueError('Invalid rigid transform')
    return value.copy()


class ArmMapper:
    def __init__(self, axes, flange_to_tcp, position_scale=.25, rotation_scale=1.):
        self.axes = np.asarray(axes, dtype=float)
        check = np.eye(4); check[:3, :3] = self.axes
        transform(check)
        self.tool = transform(flange_to_tcp)
        self.position_scale = float(position_scale)
        self.rotation_scale = float(rotation_scale)
        if not (np.isfinite([position_scale, rotation_scale]).all()
                and position_scale > 0 and rotation_scale >= 0):
            raise ValueError('Invalid mapping scales')
        self.wrist0 = self.flange0 = self.tcp0 = None

    def reset(self, wrist, flange):
        self.wrist0 = transform(wrist)
        self.flange0 = transform(flange)
        self.tcp0 = self.flange0 @ self.tool

    def target_tcp(self, wrist):
        if self.wrist0 is None:
            raise RuntimeError('Align arm mapper before following')
        wrist = transform(wrist)
        out = self.tcp0.copy()
        out[:3, 3] += self.position_scale * self.axes @ (wrist[:3, 3] - self.wrist0[:3, 3])
        delta = self.axes @ wrist[:3, :3] @ self.wrist0[:3, :3].T @ self.axes.T
        delta = Rotation.from_rotvec(Rotation.from_matrix(delta).as_rotvec() * self.rotation_scale)
        out[:3, :3] = delta.as_matrix() @ self.tcp0[:3, :3]
        return out

    def target(self, wrist):
        return self.target_tcp(wrist) @ np.linalg.inv(self.tool)


def smooth_tcp(previous, target, elapsed, position_tau_s, rotation_tau_s):
    """First-order low-pass of the mapped target, including shortest-arc rotation."""
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid smoothing elapsed time')
    position_gain = -np.expm1(-elapsed / position_tau_s) if position_tau_s > 0 else 1.
    rotation_gain = -np.expm1(-elapsed / rotation_tau_s) if rotation_tau_s > 0 else 1.
    out = previous.copy()
    out[:3, 3] += position_gain * (target[:3, 3] - previous[:3, 3])
    rotation_delta = Rotation.from_matrix(target[:3, :3] @ previous[:3, :3].T).as_rotvec()
    out[:3, :3] = Rotation.from_rotvec(rotation_gain * rotation_delta).as_matrix() @ previous[:3, :3]
    return out
