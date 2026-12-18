"""Base class for hand retargeting optimizers."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np

from ..robot import RobotWrapper


# Project root for asset path resolution
_THIS_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _THIS_FILE.parent.parent / "resources"


class BaseOptimizer(ABC):
    """Base class for hand retargeting optimizers.

    All parameters are read from configuration dict (loaded from YAML).
    Supports multiple robot hands (Wuji Hand, Shadow Hand, etc.) via configuration.
    """

    ROBOT_CONFIGS = {'inspire_hand': {'link1_names': ['thumb_proximal',
                                      'index_proximal',
                                      'middle_proximal',
                                      'ring_proximal',
                                      'pinky_proximal'],
                      'link3_names': ['thumb_proximal',
                                      'index_proximal',
                                      'middle_proximal',
                                      'ring_proximal',
                                      'pinky_proximal'],
                      'link4_names': ['thumb_intermediate',
                                      'index_intermediate',
                                      'middle_intermediate',
                                      'ring_intermediate',
                                      'pinky_intermediate'],
                      'num_fingers': 5,
                      'origin_link': 'hand_base_link',
                      'tip_links': ['thumb_tip',
                                    'index_tip',
                                    'middle_tip',
                                    'ring_tip',
                                    'pinky_tip'],
                      'urdf_file': {'left': 'inspire_hand_left.urdf',
                                    'right': 'inspire_hand_right.urdf'},
                      'urdf_subdir': 'assets/inspire_hand'}}

    def __init__(self, config: dict):
        """Initialize optimizer from configuration dict.

        Args:
            config: Configuration dict (typically loaded from YAML)
        """
        self.config = config

        # Extract optimizer config
        opt_config = config.get('optimizer', {})
        self.hand_side = opt_config.get('hand_side', 'right').lower()
        if self.hand_side not in ['right', 'left']:
            raise ValueError(f"hand_side must be 'right' or 'left', got {self.hand_side}")

        # Extract retarget config
        retarget_config = config.get('retarget', {})
        self.norm_delta = retarget_config.get('norm_delta', 0.04)

        # Extract robot config
        robot_config = config.get('robot', {})
        robot_type = robot_config.get('type', 'urdf_hand')

        robot_defaults = self.ROBOT_CONFIGS.get(robot_type, {})

        # Load URDF - support custom path or use default
        urdf_path = robot_config.get('urdf_path')
        if urdf_path:
            # Custom URDF path (absolute or relative to package root)
            urdf_path = Path(urdf_path)
            if not urdf_path.is_absolute():
                urdf_path = _PROJECT_ROOT / urdf_path
            urdf_path = str(urdf_path.resolve())
        else:
            # Default URDF path based on robot type and hand side
            if not robot_defaults:
                raise ValueError("robot.urdf_path is required for custom hands")
            urdf_subdir = robot_defaults['urdf_subdir']
            # Check for custom urdf_file config (e.g., for Menagerie with rh_/lh_ prefixes)
            urdf_file_config = robot_defaults.get('urdf_file')
            if urdf_file_config and isinstance(urdf_file_config, dict):
                urdf_filename = urdf_file_config.get(self.hand_side, f"{self.hand_side}.urdf")
            else:
                urdf_filename = f"{self.hand_side}.urdf"
            urdf_path = str((_PROJECT_ROOT / urdf_subdir / urdf_filename).resolve())

        self.robot = RobotWrapper(urdf_path)
        self.num_joints = self.robot.model.nq

        # Parse mimic joints from URDF
        self._parse_mimic_joints(urdf_path)

        self.num_opt_vars = len(self.independent_indices)

        # Apply joint limit overrides from config
        lower_bounds = self.robot.joint_limits[:, 0].copy()
        upper_bounds = self.robot.joint_limits[:, 1].copy()
        clamp_config = retarget_config.get('clamp_joint_lower', {})
        if clamp_config:
            for pattern, min_val in clamp_config.items():
                for ji in range(1, self.robot.model.njoints):
                    jname = self.robot.model.names[ji]
                    idx_q = self.robot.model.joints[ji].idx_q
                    nq = self.robot.model.joints[ji].nq
                    if nq > 0 and pattern in jname:
                        if lower_bounds[idx_q] < min_val:
                            lower_bounds[idx_q] = min_val

        # Intersect actuator bounds with every dependent joint's limits.
        # This keeps the affine coupling exact, without dependent-joint clipping.
        for dependent, (source, ratio, offset) in self.mimic_map.items():
            if ratio == 0:
                if not lower_bounds[dependent] <= offset <= upper_bounds[dependent]:
                    raise ValueError("constant coupled joint violates limits")
                continue
            endpoints = sorted(((lower_bounds[dependent] - offset) / ratio,
                                (upper_bounds[dependent] - offset) / ratio))
            lower_bounds[source] = max(lower_bounds[source], endpoints[0])
            upper_bounds[source] = min(upper_bounds[source], endpoints[1])
            if lower_bounds[source] > upper_bounds[source]:
                raise ValueError("coupling has no feasible actuator interval")
        self.opt_lower_bounds = lower_bounds
        self.opt_upper_bounds = upper_bounds
        # Link names - from config or robot defaults
        self.origin_link_name = robot_config.get('origin_link', robot_defaults.get('origin_link'))
        self.task_link_names = robot_config.get('tip_links', robot_defaults.get('tip_links'))
        self.link1_names = robot_config.get('link1_names', robot_defaults.get('link1_names'))
        self.link3_names = robot_config.get('link3_names', robot_defaults.get('link3_names'))
        self.link4_names = robot_config.get('link4_names', robot_defaults.get('link4_names'))
        self.task_offsets = self._resolve_link_offsets(
            robot_config.get('tip_offsets', robot_defaults.get('tip_offsets')),
            len(self.task_link_names),
        )
        self.link3_offsets = self._resolve_link_offsets(
            robot_config.get('link3_offsets', robot_defaults.get('link3_offsets')),
            len(self.link3_names),
        )
        self.link4_offsets = self._resolve_link_offsets(
            robot_config.get('link4_offsets', robot_defaults.get('link4_offsets')),
            len(self.link4_names),
        )
        neutral_qpos = robot_config.get('neutral_qpos', robot_defaults.get('neutral_qpos'))
        self.neutral_qpos = None if neutral_qpos is None else np.asarray(neutral_qpos, dtype=np.float64)

        self.num_fingers = robot_config.get('num_fingers', robot_defaults.get('num_fingers', 5))
        self.mp_finger_indices = list(range(self.num_fingers))

        # Store last solution for warm start
        self.last_qpos = None

    @staticmethod
    def _resolve_link_offsets(offsets_config, count: int) -> np.ndarray:
        """Normalize per-link local offsets to shape (count, 3)."""
        offsets = np.zeros((count, 3), dtype=np.float64)
        if offsets_config is None:
            return offsets

        arr = np.asarray(offsets_config, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size != 3:
                raise ValueError(f"Offset must have 3 values, got shape {arr.shape}")
            offsets[:] = arr.reshape(1, 3)
            return offsets
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Offsets must have shape (N, 3), got {arr.shape}")

        n = min(count, arr.shape[0])
        offsets[:n] = arr[:n]
        return offsets

    def _parse_mimic_joints(self, urdf_path: str):
        """Parse mimic joint relationships from URDF.

        Sets up:
            self.independent_indices: indices of independent joints in full qpos
            self.mimic_map: dict mapping mimic_qidx -> (source_qidx, multiplier, offset)
            self.has_mimic: whether any mimic joints exist
        """
        # Build joint name -> idx_q mapping from pinocchio model
        joint_name_to_qidx = {}
        for ji in range(1, self.robot.model.njoints):
            jname = self.robot.model.names[ji]
            nq = self.robot.model.joints[ji].nq
            if nq > 0:
                joint_name_to_qidx[jname] = self.robot.model.joints[ji].idx_q

        # Parse URDF XML for mimic tags
        self.mimic_map = {}  # mimic_qidx -> (source_qidx, multiplier, offset)
        try:
            tree = ET.parse(urdf_path)
            root = tree.getroot()
            for joint_elem in root.iter('joint'):
                mimic_elem = joint_elem.find('mimic')
                if mimic_elem is not None:
                    joint_name = joint_elem.get('name')
                    source_name = mimic_elem.get('joint')
                    multiplier = float(mimic_elem.get('multiplier', '1.0'))
                    offset = float(mimic_elem.get('offset', '0.0'))

                    if joint_name in joint_name_to_qidx and source_name in joint_name_to_qidx:
                        mimic_qidx = joint_name_to_qidx[joint_name]
                        source_qidx = joint_name_to_qidx[source_name]
                        self.mimic_map[mimic_qidx] = (source_qidx, multiplier, offset)
        except (ET.ParseError, FileNotFoundError):
            pass

        # Controlled coupling uses the same independent-coordinate machinery as
        # URDF mimic joints, so FK and all semantic Jacobians share dq/dz.
        relations = self.config.get('retarget', {}).get('controlled_coupling', {}).get('relations', [])
        for relation in relations:
            dependent = relation['joint']
            source = relation['source']
            if dependent not in joint_name_to_qidx or source not in joint_name_to_qidx:
                raise ValueError(f"unknown coupled joint: {dependent} / {source}")
            di, si = joint_name_to_qidx[dependent], joint_name_to_qidx[source]
            ratio, offset = float(relation.get('ratio', 1.0)), float(relation.get('offset', 0.0))
            if di == si or di in self.mimic_map or not np.isfinite([ratio, offset]).all():
                raise ValueError("invalid or duplicate controlled coupling")
            self.mimic_map[di] = (si, ratio, offset)
        if relations and any(source in self.mimic_map for source, _, _ in self.mimic_map.values()):
            raise ValueError("controlled coupling sources must be independent (no chains)")

        # Determine independent joint indices
        mimic_indices = set(self.mimic_map.keys())
        self.independent_indices = np.array(
            [i for i in range(self.num_joints) if i not in mimic_indices],
            dtype=np.int64
        )
        self.has_mimic = len(self.mimic_map) > 0

        if self.has_mimic:
            # Precompute gradient mapping: for each independent joint, which mimic joints depend on it?
            # mimic_dependents[source_qidx] = [(mimic_qidx, multiplier), ...]
            self._mimic_dependents = {}
            for mimic_qidx, (source_qidx, mult, offset) in self.mimic_map.items():
                if source_qidx not in self._mimic_dependents:
                    self._mimic_dependents[source_qidx] = []
                self._mimic_dependents[source_qidx].append((mimic_qidx, mult))

    def expand_to_full_qpos(self, opt_vars: np.ndarray) -> np.ndarray:
        """Expand independent joint values to full qpos with mimic constraints.

        Args:
            opt_vars: (num_opt_vars,) independent joint values

        Returns:
            full_qpos: (num_joints,) full joint vector with mimic values filled in
        """
        if not self.has_mimic:
            return opt_vars.copy()

        full_qpos = np.zeros(self.num_joints, dtype=np.float64)
        full_qpos[self.independent_indices] = opt_vars

        for mimic_qidx, (source_qidx, mult, offset) in self.mimic_map.items():
            full_qpos[mimic_qidx] = full_qpos[source_qidx] * mult + offset

        # Clip mimic joints to their limits
        full_qpos = np.clip(full_qpos, self.opt_lower_bounds, self.opt_upper_bounds)
        return full_qpos

    def map_gradient_to_independent(self, full_grad: np.ndarray) -> np.ndarray:
        """Map full gradient to independent joint gradient using chain rule.

        For mimic joint j with q_j = q_src * mult + offset:
            dL/dq_src += dL/dq_j * mult

        Args:
            full_grad: (num_joints,) gradient w.r.t. full qpos

        Returns:
            opt_grad: (num_opt_vars,) gradient w.r.t. independent joints
        """
        if not self.has_mimic:
            return full_grad.copy()

        # Start with direct gradients for independent joints
        mapped_grad = full_grad.copy()

        # Add chain rule contributions from mimic joints
        for source_qidx, deps in self._mimic_dependents.items():
            for mimic_qidx, mult in deps:
                mapped_grad[source_qidx] += mapped_grad[mimic_qidx] * mult

        return mapped_grad[self.independent_indices]

    def active_actuation_matrix(self) -> np.ndarray:
        """Return ``dq/dz`` from independent coordinates to full qpos."""
        matrix = np.zeros((self.num_joints, self.num_opt_vars), dtype=np.float64)
        active_columns = {
            int(q_index): column
            for column, q_index in enumerate(self.independent_indices)
        }
        for q_index, column in active_columns.items():
            matrix[q_index, column] = 1.0
        for mimic_index, (source_index, multiplier, _offset) in self.mimic_map.items():
            source_index = int(source_index)
            if source_index not in active_columns:
                raise ValueError(
                    f"mimic source {source_index} is not an independent coordinate"
                )
            matrix[int(mimic_index), active_columns[source_index]] = float(multiplier)
        return matrix

    def map_jacobian_to_independent(self, full_jacobian: np.ndarray) -> np.ndarray:
        """Map a Jacobian's final full-qpos dimension into active coordinates."""
        jacobian = np.asarray(full_jacobian, dtype=np.float64)
        if jacobian.ndim == 0 or jacobian.shape[-1] != self.num_joints:
            raise ValueError(
                f"expected final Jacobian dimension {self.num_joints}, got {jacobian.shape}"
            )
        return jacobian @ self.active_actuation_matrix()

    @classmethod
    def from_config(cls, config: dict) -> "BaseOptimizer":
        """Create optimizer from configuration dict.

        Args:
            config: Configuration dict

        Returns:
            Optimizer instance
        """
        opt_type = config.get('optimizer', {}).get('type')

        if opt_type == 'ApertureOptimizer':
            from .aperture_optimizer import ApertureOptimizer
            return ApertureOptimizer(config)
        if opt_type == 'HierarchicalApertureRecoveryOptimizer':
            from .hierarchical_optimizer import HierarchicalApertureRecoveryOptimizer
            return HierarchicalApertureRecoveryOptimizer(config)
        raise ValueError(f"Unknown optimizer type: {opt_type}")

    @abstractmethod
    def solve(
        self,
        mediapipe_keypoints: np.ndarray,
        last_qpos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Solve for joint angles.

        Args:
            mediapipe_keypoints: (21, 3) MediaPipe keypoints in wrist frame
            last_qpos: Initial guess for optimization (warm start)

        Returns:
            qpos: (num_joints,) joint angles
        """
        pass

    @abstractmethod
    def compute_cost(
        self,
        qpos: np.ndarray,
        mediapipe_keypoints: np.ndarray,
    ) -> float:
        """Compute cost for given joint angles.

        Args:
            qpos: Joint angles
            mediapipe_keypoints: (21, 3) MediaPipe keypoints

        Returns:
            cost: Total loss value
        """
        pass

    # =========================================================================
    # Common helper methods (shared by subclasses)
    # =========================================================================

    def _get_init_qpos(self, last_qpos: Optional[np.ndarray]) -> np.ndarray:
        """Get initial qpos for optimization (independent joints only, clipped).

        Args:
            last_qpos: Optional last qpos from caller (full qpos)

        Returns:
            Initial values for independent joints (num_opt_vars,)
        """
        if last_qpos is not None:
            full_qpos = np.asarray(last_qpos, dtype=np.float64)
        elif self.last_qpos is not None:
            full_qpos = self.last_qpos
        elif self.neutral_qpos is not None:
            full_qpos = self.neutral_qpos
        else:
            full_qpos = (self.opt_lower_bounds + self.opt_upper_bounds) / 2.0

        full_qpos = np.clip(full_qpos, self.opt_lower_bounds, self.opt_upper_bounds)
        return full_qpos[self.independent_indices]
