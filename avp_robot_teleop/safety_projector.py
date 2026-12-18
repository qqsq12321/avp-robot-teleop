"""Joint-limit, velocity-limit, and acceleration-limit safety projection."""

from __future__ import annotations

from typing import Any

import numpy as np


class SafetyProjector:
    """Project retargeted joint positions into a simple safe set.

    This first safety layer enforces:
    - robot joint position limits
    - per-frame joint velocity limits, expressed as max_delta per frame
    - optional per-frame joint acceleration limits, expressed as the maximum
      change in delta per frame

    The projection operates on independent joints and expands mimic joints
    through the optimizer, so mimic relationships are preserved.
    """

    def __init__(
        self,
        optimizer: Any,
        *,
        max_delta: float | list[float] | np.ndarray = 0.08,
        max_acc_delta: float | list[float] | np.ndarray | None = None,
    ):
        self.optimizer = optimizer
        self.independent_indices = np.asarray(optimizer.independent_indices, dtype=np.int64)
        self.lower = np.asarray(optimizer.opt_lower_bounds, dtype=np.float64)[self.independent_indices]
        self.upper = np.asarray(optimizer.opt_upper_bounds, dtype=np.float64)[self.independent_indices]
        self.max_delta = self._normalize_limit(max_delta, len(self.independent_indices), "max_delta")
        self.max_acc_delta = (
            None
            if max_acc_delta is None
            else self._normalize_limit(max_acc_delta, len(self.independent_indices), "max_acc_delta")
        )
        self.prev_qpos: np.ndarray | None = None
        self.prev_delta: np.ndarray | None = None
        self.last_info = self._empty_info()

    @classmethod
    def from_config(cls, optimizer: Any, config: dict | None) -> "SafetyProjector | None":
        config = config or {}
        if not config.get("enabled", False):
            return None

        max_delta = config.get("max_delta")
        if max_delta is None:
            max_delta = config.get("max_delta_rad")
        if max_delta is None:
            max_delta = config.get("max_delta_per_frame")

        if max_delta is None and "max_velocity_rad_s" in config:
            control_dt = float(config.get("control_dt", 0.01))
            max_delta = float(config["max_velocity_rad_s"]) * control_dt
        if max_delta is None:
            max_delta = 0.08

        max_acc_delta = config.get("max_acc_delta")
        if max_acc_delta is None:
            max_acc_delta = config.get("max_acc_delta_rad")
        if max_acc_delta is None:
            max_acc_delta = config.get("max_acc_delta_per_frame")

        if max_acc_delta is None and "max_acceleration_rad_s2" in config:
            control_dt = float(config.get("control_dt", 0.01))
            max_acc_delta = float(config["max_acceleration_rad_s2"]) * control_dt * control_dt

        return cls(optimizer, max_delta=max_delta, max_acc_delta=max_acc_delta)

    @staticmethod
    def _normalize_limit(value, size: int, name: str) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            if float(arr) < 0:
                raise ValueError(f"{name} must be non-negative")
            return np.full(size, float(arr), dtype=np.float64)
        if arr.shape != (size,):
            raise ValueError(f"{name} must be scalar or shape ({size},), got {arr.shape}")
        if np.any(arr < 0):
            raise ValueError(f"{name} must be non-negative")
        return arr

    @staticmethod
    def _empty_info() -> dict:
        return {
            "enabled": True,
            "initialized": False,
            "joint_limit_clipped": 0,
            "velocity_clipped": 0,
            "acceleration_clipped": 0,
            "max_abs_delta": 0.0,
            "max_abs_acc_delta": 0.0,
        }

    def reset(self):
        self.prev_qpos = None
        self.prev_delta = None
        self.last_info = self._empty_info()

    def project(self, q_des: np.ndarray) -> np.ndarray:
        q_des = np.asarray(q_des, dtype=np.float64)
        if q_des.shape != (self.optimizer.num_joints,):
            raise ValueError(f"Expected q_des shape ({self.optimizer.num_joints},), got {q_des.shape}")

        q_des_ind = q_des[self.independent_indices]
        clipped_des_ind = np.clip(q_des_ind, self.lower, self.upper)
        joint_limit_clipped = int(np.count_nonzero(np.abs(clipped_des_ind - q_des_ind) > 1e-10))

        if self.prev_qpos is None:
            q_safe = self.optimizer.expand_to_full_qpos(clipped_des_ind).astype(np.float32)
            self.prev_qpos = q_safe.astype(np.float64)
            self.prev_delta = np.zeros_like(clipped_des_ind)
            self.last_info = {
                "enabled": True,
                "initialized": True,
                "joint_limit_clipped": joint_limit_clipped,
                "velocity_clipped": 0,
                "acceleration_clipped": 0,
                "max_abs_delta": 0.0,
                "max_abs_acc_delta": 0.0,
            }
            return q_safe

        prev_ind = self.prev_qpos[self.independent_indices]
        delta_des = clipped_des_ind - prev_ind
        delta_vel = np.clip(delta_des, -self.max_delta, self.max_delta)
        velocity_clipped = int(np.count_nonzero(np.abs(delta_vel - delta_des) > 1e-10))

        lower_delta = -self.max_delta.copy()
        upper_delta = self.max_delta.copy()

        if self.max_acc_delta is not None:
            prev_delta = (
                self.prev_delta
                if self.prev_delta is not None
                else np.zeros_like(delta_des)
            )
            lower_delta = np.maximum(lower_delta, prev_delta - self.max_acc_delta)
            upper_delta = np.minimum(upper_delta, prev_delta + self.max_acc_delta)

        delta = np.minimum(np.maximum(delta_des, lower_delta), upper_delta)
        if self.max_acc_delta is not None:
            acc_delta = delta - prev_delta
            acceleration_clipped = int(np.count_nonzero(np.abs(delta - delta_vel) > 1e-10))
            max_abs_acc_delta = float(np.max(np.abs(acc_delta))) if acc_delta.size else 0.0
        else:
            acc_delta = np.zeros_like(delta)
            acceleration_clipped = 0
            max_abs_acc_delta = 0.0

        q_safe_ind = np.clip(prev_ind + delta, self.lower, self.upper)
        q_safe = self.optimizer.expand_to_full_qpos(q_safe_ind).astype(np.float32)
        self.prev_qpos = q_safe.astype(np.float64)
        self.prev_delta = delta.astype(np.float64)
        self.last_info = {
            "enabled": True,
            "initialized": True,
            "joint_limit_clipped": joint_limit_clipped,
            "velocity_clipped": velocity_clipped,
            "acceleration_clipped": acceleration_clipped,
            "max_abs_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "max_abs_acc_delta": max_abs_acc_delta,
        }
        return q_safe

    def get_last_info(self) -> dict:
        return dict(self.last_info)


__all__ = ["SafetyProjector"]
