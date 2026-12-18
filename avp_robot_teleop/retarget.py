"""Unified retargeting interface for Wuji Hand.

Provides a high-level interface that handles:
- MediaPipe coordinate transformation
- Optional rotation adjustment
- Optimizer selection (TipDirVec/FullHandVec/Adaptive)
- Low-pass filtering

Usage:
    retargeter = Retargeter.from_yaml("config/mediapipe/mediapipe_shadow_hand.yaml", hand_side="right")
    qpos = retargeter.retarget(raw_keypoints)  # (21, 3) -> (20,)
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import yaml

from .optimizer import BaseOptimizer, LPFilter
from .mediapipe import apply_mediapipe_transformations
from .safety_projector import SafetyProjector
from .collision_projector import CollisionCBFProjector
from .optimizer.grasp import PinchIntentTracker
from .optimizer.morphology import build_palm_frame, human_functional_candidates


class Retargeter:
    """Unified retargeting interface for Wuji Hand.

    Encapsulates the complete retargeting pipeline:
    1. MediaPipe coordinate transformation (raw -> wrist frame)
    2. Optional rotation adjustment (configured via mediapipe_rotation)
    3. IK optimization (TipDirVec/FullHandVec/Adaptive)
    4. Low-pass filtering for smooth output

    Attributes:
        optimizer: The underlying optimizer instance
        lp_filter: Low-pass filter for smoothing
        hand_side: 'left' or 'right'
    """

    def __init__(self, config: dict, hand_side: str = "right"):
        """Initialize retargeter.

        Args:
            config: Configuration dict (from YAML)
            hand_side: 'left' or 'right'
        """
        self.config = config
        self.hand_side = hand_side.lower()

        if self.hand_side not in ['left', 'right']:
            raise ValueError(f"hand_side must be 'left' or 'right', got {hand_side}")

        # Ensure hand_side in config
        if 'optimizer' not in config:
            config['optimizer'] = {}
        config['optimizer']['hand_side'] = self.hand_side

        # Create optimizer
        self.optimizer = BaseOptimizer.from_config(config)

        # Create low-pass filter
        retarget_config = config.get('retarget', {})
        lp_alpha = retarget_config.get('lp_alpha', 0.2)
        self.lp_filter = LPFilter(lp_alpha)

        # Rotation adjustment
        self.rotation_xyz = retarget_config.get('mediapipe_rotation', {})

        # Optional safety projection (joint limits + velocity limits).
        self.safety_projector = SafetyProjector.from_config(
            self.optimizer,
            config.get('safety', {}),
        )
        self.collision_projector = CollisionCBFProjector.from_config(
            self.optimizer,
            config.get('collision_safety', {}),
        )
        exemption = config.get("collision_safety", {}).get("intentional_pinch_exemption", {})
        self._collision_intent_tracker = None
        if self.collision_projector is not None and exemption.get("enabled", False):
            intent = retarget_config.get("intent", {})
            self._collision_intent_tracker = PinchIntentTracker(
                enter_m=float(intent.get("pinch_enter_m", 0.025)),
                exit_m=float(intent.get("pinch_exit_m", 0.040)),
                switch_margin_m=float(intent.get("switch_margin_m", 0.005)),
                minimum_active_frames=int(intent.get("minimum_active_frames", 3)),
            )

    def _update_collision_intentional_pinch(self, mediapipe_kp: np.ndarray) -> None:
        if self.collision_projector is None or self._collision_intent_tracker is None:
            return
        frame = build_palm_frame(mediapipe_kp, self.hand_side)
        distances, axes = human_functional_candidates(mediapipe_kp, frame)
        intent = self._collision_intent_tracker.update(distances, axes)
        self.collision_projector.set_intentional_pinch_active_finger(
            intent.finger_index if intent.active else None
        )

    @classmethod
    def from_yaml(cls, yaml_path: str, hand_side: str = "right") -> "Retargeter":
        """Create retargeter from YAML configuration file.

        Args:
            yaml_path: Path to YAML configuration file
            hand_side: 'left' or 'right'

        Returns:
            Retargeter instance
        """
        path = Path(yaml_path).resolve()
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        return cls.from_config(config, hand_side, base_dir=path.parent)

    @classmethod
    def from_config(cls, config: dict, hand_side: str = "right", *, base_dir: Path | None = None) -> "Retargeter":
        """Create a retargeter, resolving local resources from its declaring file."""
        if base_dir is not None:
            config = deepcopy(config)
            for group, key in (("robot", "urdf_path"), ("retarget", "morphology_profile")):
                section = config.get(group, {})
                value = section.get(key)
                if isinstance(value, str):
                    local = base_dir / value
                    if local.is_file() or (group == "robot" and "fingers" in section):
                        section[key] = str(local.resolve())
        return cls(config, hand_side)

    def retarget(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
        object_pose: Optional[dict] = None,
        timestamp_s: Optional[float] = None,
    ) -> np.ndarray:
        """Retarget raw MediaPipe keypoints to joint angles.

        Args:
            raw_keypoints: (21, 3) raw MediaPipe keypoints
            apply_filter: Whether to apply low-pass filter
            object_pose: Optional thin-object pose for optimizers that
                support object-aware contact retargeting.

        Returns:
            qpos: (20,) joint angles
        """
        raw_keypoints = np.asarray(raw_keypoints, dtype=np.float64)
        if raw_keypoints.shape != (21, 3) or not np.isfinite(raw_keypoints).all():
            raise ValueError("Expected finite (21, 3) landmarks")
        # Apply coordinate transformation
        mediapipe_kp = (raw_keypoints.copy() if self.config.get("optimizer", {}).get("type") == "ApertureOptimizer"
                        else apply_mediapipe_transformations(raw_keypoints, self.hand_side))

        # Apply rotation adjustment if configured
        if self.rotation_xyz:
            mediapipe_kp = self._apply_rotation(mediapipe_kp)
        self._update_collision_intentional_pinch(mediapipe_kp)

        # Solve IK
        if object_pose is not None:
            if not hasattr(self.optimizer, "solve_with_object"):
                raise ValueError(
                    f"{type(self.optimizer).__name__} does not support object-aware retargeting"
                )
            qpos = self.optimizer.solve_with_object(mediapipe_kp, object_pose)
        else:
            if timestamp_s is not None and hasattr(self.optimizer, "solve_timestamped"):
                qpos = self.optimizer.solve_timestamped(mediapipe_kp, timestamp_s)
            else:
                qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            qpos = self.lp_filter.next(qpos)

        if self.safety_projector is not None:
            qpos = self.safety_projector.project(qpos)
        if self.collision_projector is not None:
            qpos = self.collision_projector.project(qpos)

        return qpos

    def retarget_verbose(
        self,
        raw_keypoints: np.ndarray,
        apply_filter: bool = True,
        object_pose: Optional[dict] = None,
        timestamp_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Retarget with verbose output for visualization.

        Args:
            raw_keypoints: (21, 3) raw MediaPipe keypoints
            apply_filter: Whether to apply low-pass filter
            object_pose: Optional thin-object pose for optimizers that
                support object-aware contact retargeting.

        Returns:
            Tuple of (qpos, verbose_dict) where verbose_dict contains:
                - mediapipe_kp: Transformed keypoints
                - qpos_unfiltered: Joint angles before filtering
                - qpos: Final joint angles
                - cost: Optimization cost
                - pinch_alphas: (AdaptiveOptimizer only) alpha values
        """
        raw_keypoints = np.asarray(raw_keypoints, dtype=np.float64)
        if raw_keypoints.shape != (21, 3) or not np.isfinite(raw_keypoints).all():
            raise ValueError("Expected finite (21, 3) landmarks")
        # Apply coordinate transformation
        mediapipe_kp = (raw_keypoints.copy() if self.config.get("optimizer", {}).get("type") == "ApertureOptimizer"
                        else apply_mediapipe_transformations(raw_keypoints, self.hand_side))

        # Apply rotation adjustment if configured
        if self.rotation_xyz:
            mediapipe_kp = self._apply_rotation(mediapipe_kp)
        self._update_collision_intentional_pinch(mediapipe_kp)

        # Solve IK
        if object_pose is not None:
            if not hasattr(self.optimizer, "solve_with_object"):
                raise ValueError(
                    f"{type(self.optimizer).__name__} does not support object-aware retargeting"
                )
            qpos = self.optimizer.solve_with_object(mediapipe_kp, object_pose)
        else:
            if timestamp_s is not None and hasattr(self.optimizer, "solve_timestamped"):
                qpos = self.optimizer.solve_timestamped(mediapipe_kp, timestamp_s)
            else:
                qpos = self.optimizer.solve(mediapipe_kp)

        # Apply filter
        if apply_filter:
            filtered_qpos = self.lp_filter.next(qpos)
        else:
            filtered_qpos = qpos
        qpos_before_safety = filtered_qpos.copy()
        if self.safety_projector is not None:
            filtered_qpos = self.safety_projector.project(filtered_qpos)
        qpos_before_collision_safety = filtered_qpos.copy()
        if self.collision_projector is not None:
            filtered_qpos = self.collision_projector.project(filtered_qpos)

        # Build verbose dict
        verbose_dict = {
            'mediapipe_kp': mediapipe_kp.copy(),
            'qpos_unfiltered': qpos.copy(),
            'qpos_before_safety': qpos_before_safety.copy(),
            'qpos_before_collision_safety': qpos_before_collision_safety.copy(),
            'qpos': filtered_qpos.copy(),
            'cost': (
                self.optimizer.compute_cost_with_object(qpos, mediapipe_kp, object_pose)
                if object_pose is not None and hasattr(self.optimizer, "compute_cost_with_object")
                else self.optimizer.compute_cost(qpos, mediapipe_kp)
            ),
        }

        # Add optimizer-specific data
        if hasattr(self.optimizer, '_compute_pinch_alpha'):
            verbose_dict['pinch_alphas'] = self.optimizer._compute_pinch_alpha(mediapipe_kp)
        if hasattr(self.optimizer, 'get_thin_object_gate_info'):
            verbose_dict['thin_object_gate'] = self.optimizer.get_thin_object_gate_info()
        if hasattr(self.optimizer, 'get_diagnostics'):
            verbose_dict['optimizer_diagnostics'] = dict(self.optimizer.get_diagnostics())
        if self.safety_projector is not None:
            verbose_dict['safety_projector'] = self.safety_projector.get_last_info()
        if self.collision_projector is not None:
            verbose_dict['collision_projector'] = self.collision_projector.get_last_info()

        return filtered_qpos, verbose_dict

    def _apply_rotation(self, keypoints: np.ndarray) -> np.ndarray:
        """Apply rotation adjustment to keypoints.

        Uses extrinsic XYZ Euler angles (rotations around fixed axes).

        Args:
            keypoints: (21, 3) keypoints in wrist frame

        Returns:
            Rotated keypoints
        """
        from scipy.spatial.transform import Rotation

        x_deg = self.rotation_xyz.get('x', 0.0)
        y_deg = self.rotation_xyz.get('y', 0.0)
        z_deg = self.rotation_xyz.get('z', 0.0)

        if x_deg == 0 and y_deg == 0 and z_deg == 0:
            return keypoints

        rot = Rotation.from_euler('xyz', [x_deg, y_deg, z_deg], degrees=True)
        return keypoints @ rot.as_matrix().T

    def reset_filter(self):
        """Reset low-pass filter state."""
        self.lp_filter.reset()

    def reset(self):
        """Reset all state (filter and optimizer)."""
        self.lp_filter.reset()
        if self.safety_projector is not None:
            self.safety_projector.reset()
        if self.collision_projector is not None:
            self.collision_projector.reset()
        if self._collision_intent_tracker is not None:
            self._collision_intent_tracker.reset()
        self.optimizer.last_qpos = None
        if hasattr(self.optimizer, "reset_state"):
            self.optimizer.reset_state()
        if hasattr(self.optimizer, "_thin_object_gate"):
            self.optimizer._thin_object_gate = 0.0
        if hasattr(self.optimizer, "_thin_object_gate_info"):
            self.optimizer._thin_object_gate_info = {
                "gate": 0.0,
                "gate_raw": 0.0,
                "proximity_gate": 0.0,
                "pinch_gate": 0.0,
                "contact_dist_m": None,
                "pinch_dist_m": None,
            }

    @property
    def num_joints(self) -> int:
        """Number of joint angles."""
        return self.optimizer.num_joints


__all__ = ["Retargeter"]
