"""One actuator, two fingertips: analytic parallel-gripper retargeting."""
import numpy as np
from .base_optimizer import BaseOptimizer


class ApertureOptimizer(BaseOptimizer):
    """q is each jaw's travel in meters; total aperture is 2*q."""

    def __init__(self, config):
        super().__init__(config)
        cfg = config.get('retarget', {})
        self.closed = float(cfg.get('human_closed_distance_m', .02))
        self.open = float(cfg.get('human_open_distance_m', .10))
        self.temporal = float(cfg.get('temporal_weight', 0.0))
        if not (0 <= self.closed < self.open) or self.temporal < 0:
            raise ValueError('Invalid aperture calibration/temporal weight')
        if self.num_opt_vars != 1 or self.num_joints != 2:
            raise ValueError('ApertureOptimizer requires one actuator and two coupled jaws')

    def solve(self, mediapipe_keypoints, last_qpos=None):
        p = np.asarray(mediapipe_keypoints)
        if p.shape != (21, 3) or not np.isfinite(p).all():
            raise ValueError('Expected finite (21, 3) landmarks')
        fraction = np.clip((np.linalg.norm(p[4] - p[8]) - self.closed) /
                           (self.open - self.closed), 0, 1)
        idx = self.independent_indices[0]
        lo, hi = self.opt_lower_bounds[idx], self.opt_upper_bounds[idx]
        desired = lo + fraction * (hi - lo)
        prev = last_qpos if last_qpos is not None else self.last_qpos
        if prev is not None:
            desired = (desired + self.temporal * prev[idx]) / (1 + self.temporal)
        q = self.expand_to_full_qpos(np.array([np.clip(desired, lo, hi)]))
        self.last_qpos = q.copy()
        return q

    def compute_cost(self, qpos, mediapipe_keypoints):
        d = np.linalg.norm(mediapipe_keypoints[4] - mediapipe_keypoints[8])
        idx = self.independent_indices[0]
        desired = np.clip((d - self.closed) / (self.open - self.closed), 0, 1)
        desired *= self.opt_upper_bounds[idx] - self.opt_lower_bounds[idx]
        desired += self.opt_lower_bounds[idx]
        return float((qpos[idx] - desired) ** 2)
