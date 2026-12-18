"""Inspire and URDF-mapped aperture-first hierarchical retargeting."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields, replace
from typing import Optional

import numpy as np

from .base_optimizer import BaseOptimizer, _PROJECT_ROOT
from .grasp import (FailureHysteresis, GraspFrameConfig, PinchIntentTracker,
                    evaluate_grasp_frame, evaluate_grasp_frame_points, update_live_sphere)
from .morphology import (FINGER_NAMES, MorphologyProfile, SemanticInitializer,
                         build_semantic_targets, map_urdf_fingers,
                         robot_pose_segment_semantics)
from .qp import (HierarchicalRecoveryConfig, ImitationEvaluation, ImitationLinearization,
                 OSQPHierarchySolver, OSQPWorkspaceCache, RecoveryConfig, RecoveryResult,
                 decompose_tip_displacements, recover_hierarchical_function)
from .utils import TimingStats


@dataclass(frozen=True)
class StepProposal:
    generation: int
    sequence_id: int
    z_before: np.ndarray
    delta_base: np.ndarray
    z_base: np.ndarray
    targets: object
    intent: object
    pose_target: np.ndarray
    initialized: bool
    base_diagnostics: dict
    _staged: object = field(repr=False, compare=False)


class _HandGeometry(BaseOptimizer):
    """Optimize unique robot landmarks in independent active coordinates."""

    def __init__(self, config: dict):
        retarget = config.get("retarget", {})
        robot = config.get("robot", {})
        if "fingers" in robot:
            if "morphology_profile" in retarget:
                raise ValueError("choose robot.fingers or retarget.morphology_profile")
            mapped_robot, self.profile = map_urdf_fingers(robot)
            config = {**config, "robot": mapped_robot}
        else:
            profile = retarget["morphology_profile"]
            self.profile = (MorphologyProfile.from_dict(profile) if isinstance(profile, dict)
                            else MorphologyProfile.from_yaml(_PROJECT_ROOT / profile))
        super().__init__(config)
        self.mp_finger_indices = tuple(FINGER_NAMES.index(name) for name in self.profile.finger_order)
        self.w_landmark = float(retarget.get("w_landmark", 1.0))
        self.w_direction = float(retarget.get("w_direction", 0.1))
        self.w_pinch = float(retarget.get("w_pinch", 2.0))
        self.w_pinch_axis = float(retarget.get("w_pinch_axis", 0.0))
        self.w_pinch_rank = float(retarget.get("w_pinch_rank", 0.0))
        self.w_temporal = float(retarget.get("w_temporal", self.norm_delta))
        self.position_scale_m = float(retarget.get("position_scale_m", 0.01))
        self.pinch_scale_m = float(retarget.get("pinch_scale_m", 0.01))
        self.temporal_scale_rad = float(retarget.get("temporal_scale_rad", 0.1))
        if min(self.position_scale_m, self.pinch_scale_m, self.temporal_scale_rad) <= 0.0:
            raise ValueError("loss normalization scales must be positive")
        self.pinch_near_m = float(retarget.get("pinch_near_m", 0.02))
        self.pinch_far_m = float(retarget.get("pinch_far_m", 0.04))
        feasible = retarget.get("pinch_feasible_m", [0.001, 0.08])
        self.pinch_feasible_m = (float(feasible[0]), float(feasible[1]))
        self.pinch_rank_margin_m = float(retarget.get("pinch_rank_margin_m", 0.002))
        self._timing = TimingStats()
        self._enable_timing = True
        self._last_palm_frame = None

        def side_name(name: str) -> str:
            if self.hand_side == "left" and name.startswith("rh_"):
                return "lh_" + name[3:]
            return name

        self._mcp_indices = [self.robot.get_link_index(side_name(self.profile.mcp_links[f])) for f in self.profile.finger_order]
        self._tip_indices = [self.robot.get_link_index(name) for name in self.task_link_names]
        count = self.num_fingers
        if any(len(links) != count for links in (
                self._mcp_indices, self._tip_indices, self.link3_names, self.link4_names)):
            raise ValueError("morphology and URDF links must match the finger count")
        self._landmark_indices = []
        self._landmark_offsets = []
        self._landmark_fingers = []
        self._landmark_targets = []
        self._landmark_weights = []
        for landmark in self.profile.landmarks:
            matching_fingers = [
                index
                for index, finger in enumerate(self.profile.finger_order)
                if landmark.semantic.startswith(f"{finger}_")
            ]
            if len(matching_fingers) != 1:
                raise ValueError(f"landmark semantic must start with one profile finger: {landmark.semantic}")
            self._landmark_indices.append(self.robot.get_link_index(side_name(landmark.link)))
            self._landmark_offsets.append(landmark.offset_m)
            self._landmark_fingers.append(matching_fingers[0])
            self._landmark_targets.append(landmark.target)
            self._landmark_weights.append(landmark.weight)
        self._landmark_offsets = np.asarray(self._landmark_offsets, dtype=np.float64)
        self._landmark_weights = np.asarray(self._landmark_weights, dtype=np.float64)
        semantic_slots = {
            landmark.semantic: index
            for index, landmark in enumerate(self.profile.landmarks)
        }
        try:
            self._mcp_landmark_slots = np.asarray(
                [semantic_slots[f"{finger}_mcp"] for finger in self.profile.finger_order],
                dtype=np.int64,
            )
            self._tip_landmark_slots = np.asarray(
                [semantic_slots[f"{finger}_tip"] for finger in self.profile.finger_order],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError(f"profile must declare MCP and TIP landmarks for every finger: {error}") from error
        self._pose_segment_targets = self.profile.pose_segments
        try:
            self._pose_segment_profile_slots = np.asarray(
                [
                    [
                        (semantic_slots[f"{finger}_{start}"], semantic_slots[f"{finger}_{end}"])
                        for start, end in self._pose_segment_targets
                    ]
                    for finger in self.profile.finger_order
                ],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError(
                f"profile pose_segments require a landmark for every finger: {error}"
            ) from error
        required_profile_slots = sorted(
            set(self._mcp_landmark_slots.tolist())
            | set(self._tip_landmark_slots.tolist())
            | set(self._pose_segment_profile_slots.reshape(-1).tolist())
            | {
                index
                for index, weight in enumerate(self._landmark_weights)
                if weight > 0.0
            }
        )
        self._profile_to_optimization = {
            profile_slot: optimization_slot
            for optimization_slot, profile_slot in enumerate(required_profile_slots)
        }
        self._optimization_indices = [
            self._landmark_indices[index] for index in required_profile_slots
        ]
        self._optimization_offsets = self._landmark_offsets[required_profile_slots]
        self._mcp_optimization_slots = np.asarray(
            [self._profile_to_optimization[index] for index in self._mcp_landmark_slots],
            dtype=np.int64,
        )
        self._tip_optimization_slots = np.asarray(
            [self._profile_to_optimization[index] for index in self._tip_landmark_slots],
            dtype=np.int64,
        )
        self._pose_segment_optimization_slots = np.vectorize(
            self._profile_to_optimization.__getitem__, otypes=[np.int64]
        )(self._pose_segment_profile_slots)
        neutral = self.neutral_qpos
        if neutral is None:
            neutral = np.zeros(self.num_joints, dtype=np.float64)
        neutral = np.clip(np.asarray(neutral, dtype=np.float64), self.opt_lower_bounds, self.opt_upper_bounds)
        geometry_indices = (
            [self.robot.get_link_index(self.origin_link_name)]
            + self._mcp_indices
            + [self.robot.get_link_index(name) for name in self.link3_names]
            + [self.robot.get_link_index(name) for name in self.link4_names]
            + self._tip_indices
        )
        geometry_offsets = np.concatenate(
            [
                np.zeros((1 + 2 * count, 3), dtype=np.float64),
                self.link4_offsets,
                self.task_offsets,
            ],
            axis=0,
        )
        geometry = self.robot.compute_points_batch(neutral, geometry_indices, geometry_offsets)
        root = geometry[0]
        mcp, link3, link4, tip = np.split(geometry[1:], 4)
        self._segment_lengths = np.column_stack(
            [
                np.linalg.norm(link3 - mcp, axis=1),
                np.linalg.norm(link4 - link3, axis=1),
                np.linalg.norm(tip - link4, axis=1),
            ]
        )
        self._neutral_mcp = mcp.copy()
        self._robot_palm_frame = self._frame_from_robot_points(root, mcp)
        active_names = []
        index_to_name = {}
        for joint_id in range(1, self.robot.model.njoints):
            joint = self.robot.model.joints[joint_id]
            if joint.nq:
                index_to_name[int(joint.idx_q)] = self.robot.model.names[joint_id]
        for q_index in self.independent_indices:
            active_names.append(index_to_name[int(q_index)])
        self._semantic_initializer = SemanticInitializer(
            active_names,
            self.profile.initializer,
            self.opt_lower_bounds[self.independent_indices],
            self.opt_upper_bounds[self.independent_indices],
        )
        self._neutral_active = neutral[self.independent_indices]

    @staticmethod
    def _frame_from_robot_points(wrist: np.ndarray, mcp: np.ndarray) -> np.ndarray:
        x = (mcp[1] - mcp[-1]) if len(mcp) > 2 else (mcp[0] - mcp[1])
        y = mcp[1:].mean(axis=0) - wrist
        if len(mcp) < 5:
            if np.linalg.norm(y) <= 1e-10:
                y = np.array([0.0, 1.0, 0.0])
            if np.linalg.norm(np.cross(x, y)) <= 1e-10:
                x = np.eye(3)[int(np.argmin(np.abs(y)))]
        x = x / (np.linalg.norm(x) + 1e-12)
        y = y - (y @ x) * x
        y = y / (np.linalg.norm(y) + 1e-12)
        z = np.cross(x, y)
        z = z / (np.linalg.norm(z) + 1e-12)
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    def _prepare_targets(self, keypoints: np.ndarray):
        targets = build_semantic_targets(
            np.asarray(keypoints, dtype=np.float64),
            self._neutral_mcp,
            self._segment_lengths,
            self.hand_side,
            robot_palm_frame=self._robot_palm_frame,
            fallback_frame=self._last_palm_frame,
            finger_indices=self.mp_finger_indices,
        )
        self._last_palm_frame = targets.palm_frame
        return targets

    def _pose_target_directions(self, targets) -> np.ndarray:
        """Flatten profile-defined human segment directions in robot palm axes."""
        result = []
        for finger in range(self.num_fingers):
            for segment, (start, end) in enumerate(self._pose_segment_targets):
                vector = getattr(targets, end)[finger] - getattr(targets, start)[finger]
                result.append(vector / (np.linalg.norm(vector) + 1e-12))
        return np.concatenate(result)

    @staticmethod
    def _scaled_quadratic(error, jacobian, weight: float, scale: float):
        """Return 0.5*w*||error/scale||² and its parameter gradient."""
        error = np.asarray(error, dtype=np.float64)
        jacobian = np.asarray(jacobian, dtype=np.float64)
        coefficient = float(weight) / (float(scale) ** 2)
        return 0.5 * coefficient * float(error @ error), coefficient * (error @ jacobian)

    def _pinch_gates_from_distances(self, distances: np.ndarray) -> np.ndarray:
        distances = np.asarray(distances, dtype=np.float64)
        x = np.clip(
            (self.pinch_far_m - distances) / (self.pinch_far_m - self.pinch_near_m + 1e-12),
            0.0,
            1.0,
        )
        return x * x * (3.0 - 2.0 * x)

    def _active_pinch_weights(self, distances: np.ndarray) -> np.ndarray:
        """Gate only the closest human thumb-finger pair for this frame."""
        distances = np.asarray(distances, dtype=np.float64)
        if distances.shape != (self.num_fingers - 1,):
            raise ValueError(f"expected one distance per mapped pinch pair, got {distances.shape}")
        weights = np.zeros_like(distances)
        active_pair = int(np.argmin(distances))
        weights[active_pair] = self._pinch_gates_from_distances(distances)[active_pair]
        return weights

    @staticmethod
    def _pinch_axis_loss_and_vector_grad(
        vector: np.ndarray,
        target_axis: np.ndarray,
        weight: float,
    ):
        """Penalize a thumb-to-finger vector pointing along the wrong axis."""
        vector = np.asarray(vector, dtype=np.float64)
        target_axis = np.asarray(target_axis, dtype=np.float64)
        length = float(np.linalg.norm(vector))
        if length <= 1e-10 or weight <= 0.0:
            return 0.0, np.zeros(3, dtype=np.float64)
        unit = vector / length
        error = unit - target_axis
        normalize_jacobian = (np.eye(3) - np.outer(unit, unit)) / length
        loss = 0.5 * float(weight) * float(error @ error)
        gradient = float(weight) * (error @ normalize_jacobian)
        return loss, gradient

    def _loss_and_grad(self, qpos: np.ndarray, targets, last_qpos: Optional[np.ndarray]):
        landmark_points = self.robot.compute_points_batch(
            qpos, self._optimization_indices, self._optimization_offsets
        )
        landmark_jacobians = self.robot.compute_all_jacobians_batch_with_offsets(
            qpos, self._optimization_indices, self._optimization_offsets
        )
        mcp = landmark_points[self._mcp_optimization_slots]
        tips = landmark_points[self._tip_optimization_slots]
        j_mcp = landmark_jacobians[self._mcp_optimization_slots]
        j_tips = landmark_jacobians[self._tip_optimization_slots]
        grad = np.zeros(self.num_joints, dtype=np.float64)

        loss = 0.0
        for index, (finger, target_name, landmark_weight) in enumerate(
            zip(self._landmark_fingers, self._landmark_targets, self._landmark_weights)
        ):
            if landmark_weight <= 0.0:
                continue
            target_point = getattr(targets, target_name)[finger]
            optimization_slot = self._profile_to_optimization[index]
            error = landmark_points[optimization_slot] - target_point
            term_loss, term_grad = self._scaled_quadratic(
                error,
                landmark_jacobians[optimization_slot],
                self.w_landmark * landmark_weight,
                self.position_scale_m,
            )
            loss += term_loss
            grad += term_grad

        for index in range(self.num_fingers):
            vector = tips[index] - mcp[index]
            length = float(np.linalg.norm(vector))
            if length <= 1e-10:
                continue
            unit = vector / length
            target_vector = targets.tip[index] - targets.mcp[index]
            target_unit = target_vector / (np.linalg.norm(target_vector) + 1e-12)
            error = unit - target_unit
            loss += 0.5 * self.w_direction * float(error @ error)
            normalize_jac = (np.eye(3) - np.outer(unit, unit)) / length
            grad += self.w_direction * (error @ normalize_jac @ (j_tips[index] - j_mcp[index]))

        human_distances = np.asarray(targets.pinch_distances, dtype=np.float64)
        gates = self._active_pinch_weights(human_distances)
        robot_distances = np.zeros(self.num_fingers - 1, dtype=np.float64)
        robot_distance_jacobians = np.zeros((self.num_fingers - 1, self.num_joints), dtype=np.float64)
        for pair_index, finger in enumerate(range(1, self.num_fingers)):
            pinch_vector = tips[0] - tips[finger]
            pinch_distance = float(np.linalg.norm(pinch_vector))
            robot_distances[pair_index] = pinch_distance
            if pinch_distance > 1e-10:
                robot_distance_jacobians[pair_index] = (
                    (pinch_vector / pinch_distance) @ (j_tips[0] - j_tips[finger])
                )
            desired = float(np.clip(human_distances[pair_index], *self.pinch_feasible_m))
            residual = pinch_distance - desired
            coefficient = (
                self.w_pinch * gates[pair_index]
                / (self.pinch_scale_m ** 2)
            )
            loss += 0.5 * coefficient * residual * residual
            grad += coefficient * residual * robot_distance_jacobians[pair_index]

            axis_weight = self.w_pinch_axis * gates[pair_index]
            axis_vector = tips[finger] - tips[0]
            axis_loss, axis_vector_grad = self._pinch_axis_loss_and_vector_grad(
                axis_vector,
                targets.pinch_axes[pair_index],
                axis_weight,
            )
            loss += axis_loss
            grad += axis_vector_grad @ (j_tips[finger] - j_tips[0])

        active_pair = int(np.argmin(human_distances))
        if human_distances[active_pair] < self.pinch_far_m and self.w_pinch_rank > 0.0:
            rank_coefficient = self.w_pinch_rank / max(1, self.num_fingers - 2) / (self.pinch_scale_m ** 2)
            for other_pair in range(self.num_fingers - 1):
                if other_pair == active_pair:
                    continue
                residual = (
                    self.pinch_rank_margin_m
                    + robot_distances[active_pair]
                    - robot_distances[other_pair]
                )
                if residual <= 0.0:
                    continue
                loss += 0.5 * rank_coefficient * residual * residual
                grad += rank_coefficient * residual * (
                    robot_distance_jacobians[active_pair]
                    - robot_distance_jacobians[other_pair]
                )
        return loss, grad

    def compute_cost(self, qpos: np.ndarray, mediapipe_keypoints: np.ndarray) -> float:
        targets = self._prepare_targets(mediapipe_keypoints)
        loss, _ = self._loss_and_grad(np.asarray(qpos, dtype=np.float64), targets, None)
        return float(loss)

    def get_timing_stats(self):
        return self._timing

    def reset_timing_stats(self):
        self._timing.reset()

    def set_timing_enabled(self, enabled: bool):
        self._enable_timing = bool(enabled)

    def reset_state(self):
        """Clear sequence-dependent semantic target state."""
        self._last_palm_frame = None


class _ContactPose(_HandGeometry):
    def __init__(self, config):
        super().__init__(config)
        cfg = config.get('retarget', {})
        flat = cfg.get('flat_objective', {})
        self.align_active_tip_aperture = bool(flat.get('align_active_tip_aperture', False))
        self.aperture_alignment_beta = float(flat.get('aperture_alignment_beta', .1))
        self.alignment_minimum_m = float(cfg.get('functional_compensation', {}).get(
            'object', {}).get('minimum_thickness_m', .001))
        if not 0 < self.aperture_alignment_beta <= 1 or not np.isfinite(self.alignment_minimum_m) or self.alignment_minimum_m <= 0:
            raise ValueError('invalid aperture alignment settings')
        self.target_update = flat.get('target_update', 'incremental')
        if self.target_update not in {'absolute', 'incremental'}:
            raise ValueError('target_update must be absolute or incremental')
        if flat.get('contact_mode', 'cdp') != 'cdp' or flat.get('mcp_tip_direction_weight', 0.) != 0:
            raise ValueError('ACPO supports original C/D only, with gamma=0')
        self.a_initial = float(flat.get('a', .5))
        self.tip_scale = float(flat.get('position_scale_m', .01))
        self.direction_scale = float(flat.get('direction_scale', .155))
        self.contact_weight = float(flat.get('contact_weight', 0.))
        adaptive = flat.get('adaptive_a', {})
        self.adaptive_enabled = bool(adaptive.get('enabled', True))
        self.a_min = float(adaptive.get('a_min', .25))
        self.a_max = float(adaptive.get('a_max', .75))
        self.a_scale = float(adaptive.get('error_scale_m', .01))
        self.beta = float(adaptive.get('beta', .1))
        semantic = cfg.get('semantic', {})
        self.distance_scale = float(semantic.get('functional_distance_scale_m', .01))
        self.axis_scale = float(semantic.get('functional_axis_scale', 1.))
        # Compatibility with the old configuration; these are QP coefficients,
        # not a request to execute any hierarchy.
        weights = cfg.get('objective', cfg.get('hierarchy', {}))
        self.c_weight = float(weights.get('contact_weight', 1.))
        self.d_weight = float(weights.get('direction_weight', 1.))
        self.regularization = float(weights.get('functional_regularization', .001))
        self.temporal_regularization = float(weights.get('temporal_regularization', .001))
        self.max_delta = float(cfg.get('constraints', {}).get('max_delta_rad', .08))
        positive = [self.tip_scale,self.direction_scale,self.distance_scale,
                    self.axis_scale,self.a_scale,self.max_delta,self.c_weight,self.d_weight]
        if not np.isfinite(positive + [self.a_initial,self.a_min,self.a_max,self.beta,
            self.contact_weight,self.regularization,self.temporal_regularization]).all() or not (
            min(positive)>0 and 0<=self.a_initial<=1 and 0<=self.a_min<=self.a_max<=1
            and 0<self.beta<=1 and self.contact_weight>=0
            and self.regularization>=0 and self.temporal_regularization>=0):
            raise ValueError('invalid ACPO weights/scales/bounds')
        if self.adaptive_enabled and not self.a_min<=self.a_initial<=self.a_max:
            raise ValueError('initial a must be within adaptive bounds')
        intent = cfg.get('intent', {})
        self.intent_tracker = PinchIntentTracker(float(intent.get('pinch_enter_m', .025)),
            float(intent.get('pinch_exit_m', .04)),float(intent.get('switch_margin_m', .005)),
            int(intent.get('minimum_active_frames', 3)), pair_count=self.num_fingers - 1)
        self._solver = OSQPHierarchySolver()
        self.reset_state()

    def propose_step(self, mediapipe_keypoints, last_qpos=None):
        if self._pending_step is not None:
            raise ValueError('commit or discard the pending step first')
        staged = copy.copy(self)
        staged.intent_tracker = copy.deepcopy(self.intent_tracker)
        staged._solver = copy.deepcopy(self._solver)
        staged._last_palm_frame = copy.deepcopy(self._last_palm_frame)
        staged._previous_delta = self._previous_delta.copy()
        staged.last_qpos = copy.deepcopy(self.last_qpos)
        staged._previous_tip_target = copy.deepcopy(self._previous_tip_target)
        staged._previous_pose_target = copy.deepcopy(self._previous_pose_target)
        staged._aperture_alignment_weights = self._aperture_alignment_weights.copy()
        staged._diagnostics = copy.deepcopy(self._diagnostics)
        initialized = self._previous_pose_target is not None
        staged._solve_candidate(mediapipe_keypoints, last_qpos)
        z_before, targets, intent, pose_target = staged._candidate_context
        z_base = staged.last_qpos[self.independent_indices].copy()
        if not initialized:
            # Initialization is not a motion step and has no temporal delta.
            z_before = z_base.copy()
        p = StepProposal(self._step_generation, self._step_sequence,
            z_before.copy(), z_base-z_before, z_base, targets, intent,
            pose_target.copy(), initialized, copy.deepcopy(staged._diagnostics), staged)
        self._pending_step = p
        return p

    def _check_proposal(self, proposal):
        if (proposal is not self._pending_step or proposal.generation != self._step_generation
                or proposal.sequence_id != self._step_sequence):
            raise ValueError('stale, duplicate or foreign step proposal')

    def discard_step(self, proposal):
        self._check_proposal(proposal)
        self._pending_step = None
        self._step_sequence += 1

    def commit_step(self, proposal, z_final, diagnostics=None):
        self._check_proposal(proposal)
        z_final = np.asarray(z_final, dtype=float)
        lo, hi = self.opt_lower_bounds[self.independent_indices], self.opt_upper_bounds[self.independent_indices]
        if (z_final.shape != (self.num_opt_vars,) or not np.isfinite(z_final).all()
                or np.any(z_final < lo-1e-9) or np.any(z_final > hi+1e-9)):
            raise ValueError('invalid final joint configuration')
        if proposal.initialized and np.any(np.abs(z_final-proposal.z_before) > self.max_delta+1e-6):
            raise ValueError('final step exceeds total motion bound')
        staged = proposal._staged
        for name in ('intent_tracker','_solver','_last_palm_frame','_adaptive_a',
                     '_previous_tip_target','_previous_pose_target','_aperture_alignment_weights'):
            setattr(self, name, copy.deepcopy(getattr(staged, name)))
        # Preserve legacy base-QP temporal history exactly on an uncompensated step.
        self._previous_delta = (staged._previous_delta.copy() if np.array_equal(z_final,proposal.z_base)
                                else z_final-proposal.z_before)
        self.last_qpos = self.expand_to_full_qpos(z_final).copy()
        self._diagnostics = copy.deepcopy(proposal.base_diagnostics)
        self._diagnostics.update(diagnostics or {})
        self._pending_step = None
        self._step_sequence += 1
        return self.last_qpos.astype(np.float32)

    def _solve_candidate(self, mediapipe_keypoints, last_qpos=None):
        points = np.asarray(mediapipe_keypoints, dtype=np.float64)
        targets = self._prepare_targets(points)
        intent = self.intent_tracker.update(targets.pinch_distances, targets.pinch_axes)
        targets = self._align_tip_targets(targets, intent)
        pose_target = self._pose_target_directions(targets)
        z = self._get_init_qpos(last_qpos)
        self._candidate_context = (z.copy(), targets, intent, pose_target)
        if self._previous_pose_target is None:
            z = self._semantic_initializer.initialize(points,z,self._neutral_active,self.hand_side)
            z = np.clip(z,self.opt_lower_bounds[self.independent_indices],self.opt_upper_bounds[self.independent_indices])
            q = self.expand_to_full_qpos(z)
            self._previous_pose_target = pose_target.copy()
            self._previous_tip_target = targets.tip.copy()
            self.last_qpos = q.copy()
            self._diagnostics = dict(initialized=True,solver_success=True,flat_tip_weight=self._adaptive_a,
                                     active_finger=intent.finger_index,flat_contact_active=False)
            return q.astype(np.float32)
        q = self.expand_to_full_qpos(z)
        fk, jac = self.robot.compute_points_and_jacobians_batch_with_offsets(
            q, self._optimization_indices, self._optimization_offsets)
        jac = self.map_jacobian_to_independent(jac)
        ss = self._pose_segment_optimization_slots
        pose = robot_pose_segment_semantics(fk[ss[:,:,0]],fk[ss[:,:,1]],
            jac[ss[:,:,0]],jac[ss[:,:,1]],1.)
        slots = self._tip_optimization_slots
        error_m = float(np.mean(np.linalg.norm(targets.tip-fk[slots],axis=1)))
        desired_a = None
        if self.adaptive_enabled:
            desired_a = self._update_adaptive_weight(targets, error_m)
        a = self._adaptive_a
        et = (targets.tip-fk[slots]).reshape(-1)
        ep = pose_target-pose.value
        if self.target_update == 'incremental':
            et = (targets.tip-self._previous_tip_target).reshape(-1)+.1*et
            ep = pose_target-self._previous_pose_target+.1*ep
        wt,wp = self._tracking_weights(ep.size)
        j = np.vstack([wt[:,None]*jac[slots].reshape(3 * self.num_fingers, self.num_opt_vars),wp[:,None]*pose.jacobian])
        e = np.r_[wt*et,wp*ep]
        lower = np.maximum(self.opt_lower_bounds[self.independent_indices]-z,-self.max_delta)
        upper = np.minimum(self.opt_upper_bounds[self.independent_indices]-z,self.max_delta)
        result = self._solver.solve_flat(z=z,lower=lower,upper=upper,jacobian=j,error=e,
            previous_delta=self._previous_delta,functional_regularization=self.regularization,
            temporal_regularization=self.temporal_regularization)
        new_z = np.clip(z+result.delta_z,self.opt_lower_bounds[self.independent_indices],self.opt_upper_bounds[self.independent_indices])
        output = self.expand_to_full_qpos(new_z)
        self.last_qpos = output.copy()
        self._previous_delta = result.delta_z.copy()
        self._previous_pose_target = pose_target.copy()
        self._previous_tip_target = targets.tip.copy()
        self._diagnostics = dict(initialized=True,solver_success=result.success,
            used_fallback=result.used_fallback,active_finger=intent.finger_index,
            flat_tip_weight=a,adaptive_a_enabled=self.adaptive_enabled,
            adaptive_a_desired=desired_a,pre_solve_tip_error_m=error_m,
            flat_contact_active=False,flat_contact_weight=self.contact_weight,
            target_update=self.target_update)
        return output.astype(np.float32)

    def _desired_adaptive_weight(self, targets, error_m):
        return self.a_min+(self.a_max-self.a_min)*error_m/(error_m+self.a_scale)

    def _update_adaptive_weight(self, targets, error_m):
        desired=self._desired_adaptive_weight(targets,error_m)
        self._adaptive_a=(1-self.beta)*self._adaptive_a+self.beta*desired
        return desired

    def _tracking_weights(self, pose_size):
        return (np.full(3 * self.num_fingers, np.sqrt(self._adaptive_a/self.num_fingers)/self.tip_scale),
                np.full(pose_size,np.sqrt((1-self._adaptive_a)/(pose_size/3))/self.direction_scale))

    def _align_tip_targets(self, targets, intent):
        if not self.align_active_tip_aperture:
            return targets
        desired = np.zeros(self.num_fingers - 1)
        if intent.active:
            desired[int(intent.finger_index)] = 1.
        beta = self.aperture_alignment_beta
        self._aperture_alignment_weights = (1-beta)*self._aperture_alignment_weights + beta*desired
        self._aperture_alignment_weights[self._aperture_alignment_weights < 1e-6] = 0.
        original = targets.tip
        tips = original.copy()
        # Blend from original targets, including a fading previous pair on switches.
        for finger, weight in enumerate(self._aperture_alignment_weights):
            if weight == 0:
                continue
            vector = original[finger+1]-original[0]
            length = np.linalg.norm(vector)
            axis = vector/length if length > 1e-10 else targets.pinch_axes[finger]
            distance = max(float(targets.pinch_distances[finger]), self.alignment_minimum_m)
            shift = .5*weight*(length-distance)*axis
            tips[0] += shift
            tips[finger+1] -= shift
        return replace(targets, tip=tips)

    def get_diagnostics(self):
        return dict(self._diagnostics)

    def reset_state(self):
        super().reset_state()
        self._pending_step = None
        self._step_generation = getattr(self, '_step_generation', 0) + 1
        self._step_sequence = 0
        self._adaptive_a = self.a_initial
        self._aperture_alignment_weights = np.zeros(self.num_fingers - 1)
        self._previous_pose_target = self._previous_tip_target = None
        self._previous_delta = np.zeros(self.num_opt_vars)
        self.intent_tracker.reset()
        self._solver.reset()
        self._diagnostics = dict(initialized=False)


class _RecoveryKinematicsCache:
    """Per-solve exact kinematics cache keyed by independent coordinates."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self._points = {}
        self._full = {}

    @staticmethod
    def _key(z):
        value = np.ascontiguousarray(z, dtype=np.float64).reshape(-1)
        return value.shape, value.tobytes()

    def points(self, z):
        key = self._key(z)
        full = self._full.get(key)
        if full is not None:
            return full[0]
        points = self._points.get(key)
        if points is None:
            points = self.optimizer._compute_point_kinematics(z)
            self._points[key] = points
        return points

    def full(self, z):
        key = self._key(z)
        value = self._full.get(key)
        if value is None:
            value = self.optimizer._compute_full_kinematics(z)
            self._full[key] = value
            self._points[key] = value[0]
        return value


class _Recovery(_ContactPose):
    """Keep ACPO by default; jointly recover aperture, opposition and axis."""

    recovery_config_class = RecoveryConfig

    def __init__(self, config):
        super().__init__(config)
        if self.contact_weight != 0:
            raise ValueError(
                'Hierarchical retargeting requires '
                'flat_objective.contact_weight to be zero')
        cfg = config.get('retarget', {}).get('functional_recovery', {})
        self.recovery_enabled = bool(cfg.get('enabled', True))
        self.detailed_recovery_logging = bool(
            cfg.get('detailed_logging', False))
        obj = cfg.get('object', {})
        if (obj.get('type', 'sphere') != 'sphere'
                or obj.get('frame', 'robot_root') != 'robot_root'
                or obj.get('center_mode', 'base_robot_active_pair_midpoint') != 'base_robot_active_pair_midpoint'
                or obj.get('thickness_mode', 'track_live_aperture') != 'track_live_aperture'):
            raise ValueError(
                'functional recovery requires a base-robot-centered live sphere')
        self.minimum_thickness_m = float(obj.get('minimum_thickness_m', .001))
        self.maximum_thickness_m = float(obj.get('maximum_thickness_m', .1))
        if (not np.isfinite([self.minimum_thickness_m,
                             self.maximum_thickness_m]).all()
                or not 0 < self.minimum_thickness_m < self.maximum_thickness_m):
            raise ValueError('invalid live sphere thickness bounds')
        grasp_keys = {item.name for item in fields(GraspFrameConfig)}
        recovery_keys = {item.name for item in fields(
            self.recovery_config_class)}
        known = ({'enabled', 'object', 'failure_enter_frames',
                  'detailed_logging',
                  'failure_exit_frames'} | grasp_keys | recovery_keys)
        unknown = set(cfg) - known
        if unknown:
            raise ValueError('unknown functional recovery settings: '
                             + str(sorted(unknown)))
        self.grasp_config = GraspFrameConfig(**{
            key: value for key, value in cfg.items() if key in grasp_keys})
        grasp_weights = np.array([
            self.grasp_config.aperture_weight,
            self.grasp_config.opposition_weight,
            self.grasp_config.axis_weight,
        ])
        if np.any(grasp_weights <= 0):
            raise ValueError('all functional recovery weights must be positive')
        self.recovery_config = self.recovery_config_class(**{
            key: value for key, value in cfg.items() if key in recovery_keys})
        self.failure_hysteresis = FailureHysteresis(
            int(cfg.get('failure_enter_frames', 3)),
            int(cfg.get('failure_exit_frames', 3)))
        self.live_object_state = None

    def reset_state(self):
        super().reset_state()
        if hasattr(self, 'failure_hysteresis'):
            self.failure_hysteresis.reset()
        if hasattr(self, 'live_object_state'):
            self.live_object_state = None

    def _compute_point_kinematics(self, z):
        q = self.expand_to_full_qpos(z)
        return self.robot.compute_points_batch(
            q, self._optimization_indices, self._optimization_offsets)

    def _compute_full_kinematics(self, z):
        q = self.expand_to_full_qpos(z)
        points, jacobian = (
            self.robot.compute_points_and_jacobians_batch_with_offsets(
                q, self._optimization_indices, self._optimization_offsets))
        jacobian = self.map_jacobian_to_independent(jacobian)
        return points, jacobian

    def _new_recovery_kinematics_cache(self):
        return _RecoveryKinematicsCache(self)

    @staticmethod
    def full_hard_conditions(task, config):
        return (
            bool(task.aperture_error_m <= config.aperture_tolerance_m),
            bool(task.opposition <= -config.opposition_kappa),
            bool(task.axis_error_deg <= config.axis_tolerance_deg),
        )

    @staticmethod
    def _resolved_axis(axis, pair):
        """Return a finite target axis, falling back to the active pair."""
        value = np.asarray(axis, dtype=float)
        if value.shape == (3,) and np.isfinite(value).all():
            norm = float(np.linalg.norm(value))
            if norm >= 1e-9:
                return value / norm
        direction = np.asarray(pair[1], dtype=float) - np.asarray(
            pair[0], dtype=float)
        norm = float(np.linalg.norm(direction))
        if np.isfinite(direction).all() and norm >= 1e-9:
            return direction / norm
        return np.array([1.0, 0.0, 0.0])

    def _updated_live_object(self, proposal, previous, return_switch=False,
                             kinematics=None):
        if not proposal.intent.active:
            return (None, False) if return_switch else None
        finger = int(proposal.intent.finger_index)
        target_pair = proposal.targets.tip[[0, finger + 1]]
        target_axis = self._resolved_axis(
            proposal.intent.axis, target_pair)
        base_points = (self._compute_point_kinematics(proposal.z_base)
                       if kinematics is None
                       else kinematics.points(proposal.z_base))
        pair_slots = self._tip_optimization_slots[[0, finger + 1]]
        base_robot_pair = base_points[pair_slots]
        relatch = previous is None or int(previous.finger_index) != finger
        state = update_live_sphere(
            previous, True, finger, target_pair, target_axis,
            self.minimum_thickness_m, self.maximum_thickness_m,
            thickness_m=float(proposal.targets.pinch_distances[finger]),
            center_m=base_robot_pair.mean(axis=0))
        return (state, relatch) if return_switch else state

    def _functional_evaluation(self, points, jacobian, axis_reference,
                               finger_index, object_spec):
        slots = self._tip_optimization_slots[[0, finger_index + 1]]
        target_axis = self._resolved_axis(
            axis_reference, points[slots])
        if jacobian is None:
            task = evaluate_grasp_frame_points(
                points[slots], object_spec, target_axis, self.grasp_config)
        else:
            task = evaluate_grasp_frame(
                points[slots], jacobian[slots], object_spec, target_axis,
                self.grasp_config)
        if not task.valid:
            return task
        hard = self.full_hard_conditions(task, self.grasp_config)
        rows = self._functional_task_rows()
        residual = np.asarray(task.residual[list(rows)], dtype=float)
        jacobian = np.asarray(task.jacobian[list(rows)], dtype=float)
        return replace(
            task, hard_satisfied=hard, raw_failure=not all(hard),
            degradation=float(residual @ residual), residual=residual,
            jacobian=jacobian,
            loss_order=tuple(task.loss_order[index] for index in rows))

    def evaluate_function(self, z, axis_reference, finger_index, object_spec,
                          kinematics=None):
        points, jacobian = (self._compute_full_kinematics(z)
                            if kinematics is None else kinematics.full(z))
        return self._functional_evaluation(
            points, jacobian, axis_reference, finger_index, object_spec)

    def _evaluate_function_points(self, z, axis_reference, finger_index,
                                  object_spec, kinematics=None):
        points = (self._compute_point_kinematics(z) if kinematics is None
                  else kinematics.points(z))
        return self._functional_evaluation(
            points, None, axis_reference, finger_index, object_spec)

    def _imitation(self, z, proposal, kinematics=None):
        points = (self._compute_point_kinematics(z) if kinematics is None
                  else kinematics.points(z))
        tips = points[self._tip_optimization_slots]
        tip_error = float(np.mean(np.linalg.norm(
            tips - proposal.targets.tip, axis=1)))
        slots = self._pose_segment_optimization_slots
        zero_jacobian = np.zeros(points.shape + (0,), dtype=float)
        pose = robot_pose_segment_semantics(
            points[slots[:, :, 0]], points[slots[:, :, 1]],
            zero_jacobian[slots[:, :, 0]],
            zero_jacobian[slots[:, :, 1]], 1.)
        actual = pose.value.reshape(-1, 3)
        target = proposal.pose_target.reshape(-1, 3)
        pose_error = float(np.mean(np.degrees(np.arccos(np.clip(
            np.sum(actual * target, axis=1), -1, 1)))))
        return ImitationEvaluation(tip_error, pose_error)

    def _imitation_linearization(self, z, reference_z=None,
                                 kinematics=None):
        points, jacobian = (self._compute_full_kinematics(z)
                            if kinematics is None else kinematics.full(z))
        tip_jacobian = jacobian[self._tip_optimization_slots].reshape(
            3 * self.num_fingers, self.num_opt_vars)
        slots = self._pose_segment_optimization_slots
        pose = robot_pose_segment_semantics(
            points[slots[:, :, 0]], points[slots[:, :, 1]],
            jacobian[slots[:, :, 0]], jacobian[slots[:, :, 1]], 1.)
        if reference_z is None:
            tip_offset = np.zeros(3 * self.num_fingers)
            pose_offset = np.zeros(pose.value.size)
        else:
            reference_points, reference_jacobian = (
                self._compute_full_kinematics(reference_z)
                if kinematics is None else kinematics.full(reference_z))
            tip_offset = (points[self._tip_optimization_slots]
                          - reference_points[self._tip_optimization_slots]).reshape(-1)
            reference_pose = robot_pose_segment_semantics(
                reference_points[slots[:, :, 0]],
                reference_points[slots[:, :, 1]],
                reference_jacobian[slots[:, :, 0]],
                reference_jacobian[slots[:, :, 1]], 1.)
            pose_offset = pose.value - reference_pose.value
        return ImitationLinearization(
            tip_jacobian, pose.jacobian, tip_offset, pose_offset)

    def _merge_method_diagnostics(self, diagnostics):
        merged = self._method_diagnostic_defaults()
        merged.update(diagnostics)
        return merged

    def evaluate_and_recover(self, proposal, next_hysteresis, next_object):
        kinematics = self._new_recovery_kinematics_cache()
        next_object, relatch = self._updated_live_object(
            proposal, next_object, return_switch=True,
            kinematics=kinematics)
        if next_object is None:
            next_hysteresis.reset()
            return RecoveryResult(
                accepted=False, z_final=proposal.z_base.copy(),
                delta_recovery=np.zeros(self.num_opt_vars), alpha=0.,
                reason='inactive'), None, {}
        if relatch:
            next_hysteresis.reset()
        finger = int(proposal.intent.finger_index)
        axis = next_object.axis
        task = self._evaluate_function_points(
            proposal.z_base, axis, finger, next_object.spec,
            kinematics=kinematics)
        eligible = bool(proposal.initialized and proposal.intent.active
            and proposal.base_diagnostics.get('solver_success', False)
            and not proposal.base_diagnostics.get('used_fallback', False)
            and task.valid)
        failure_active, gate_diagnostics = self._update_failure_gate(
            proposal, task, next_hysteresis, eligible)
        if not proposal.initialized:
            result = RecoveryResult(
                accepted=False, z_final=proposal.z_base.copy(),
                delta_recovery=np.zeros(self.num_opt_vars), alpha=0.,
                reason='initial')
        elif not eligible:
            result = RecoveryResult(
                accepted=False, z_final=proposal.z_base.copy(),
                delta_recovery=np.zeros(self.num_opt_vars), alpha=0.,
                reason='base_fallback_or_invalid_task')
        elif not failure_active:
            result = RecoveryResult(
                accepted=False, z_final=proposal.z_base.copy(),
                delta_recovery=np.zeros(self.num_opt_vars), alpha=0.,
                reason='task_satisfied')
        elif not self.recovery_enabled:
            result = RecoveryResult(
                accepted=False, z_final=proposal.z_base.copy(),
                delta_recovery=np.zeros(self.num_opt_vars), alpha=0.,
                reason='disabled')
        else:
            recovery_task = self.evaluate_function(
                proposal.z_base, axis, finger, next_object.spec,
                kinematics=kinematics)
            result = self._run_recovery(
                proposal, recovery_task,
                (self.opt_lower_bounds[self.independent_indices],
                 self.opt_upper_bounds[self.independent_indices], self.max_delta),
                lambda z: self._imitation_linearization(
                    z, proposal.z_base, kinematics=kinematics),
                lambda z: self.evaluate_function(
                    z, axis, finger, next_object.spec,
                    kinematics=kinematics),
                lambda z: self._imitation(
                    z, proposal, kinematics=kinematics),
                evaluate_trial_task=lambda z: self._evaluate_function_points(
                    z, axis, finger, next_object.spec,
                    kinematics=kinematics))
        final = self._evaluate_function_points(
            result.z_final, axis, finger, next_object.spec,
            kinematics=kinematics)
        self._record_failure_gate_output(
            proposal, final, next_hysteresis, eligible)
        pair_slots = self._tip_optimization_slots[[0, finger + 1]]
        imitation_base = self._imitation(
            proposal.z_base, proposal, kinematics=kinematics)
        if np.array_equal(result.z_final, proposal.z_base):
            imitation_final = imitation_base
            radial_displacement = np.zeros(2)
            tangential_displacement = np.zeros(2)
        else:
            base_points = kinematics.points(proposal.z_base)
            final_points = kinematics.points(result.z_final)
            radial_displacement, tangential_displacement = (
                decompose_tip_displacements(
                    base_points[pair_slots], final_points[pair_slots],
                    next_object.spec.center_m))
            imitation_final = self._imitation(
                result.z_final, proposal, kinematics=kinematics)
        diagnostics = dict(
            functional_recovery_enabled=self.recovery_enabled,
            functional_recovery_triggered=bool(
                eligible and failure_active and self.recovery_enabled),
            functional_recovery_accepted=result.accepted,
            functional_recovery_reason=result.reason,
            functional_failure_active=failure_active,
            functional_raw_failure=task.raw_failure,
            **gate_diagnostics,
            functional_center_error_m=final.center_error_m,
            functional_aperture_error_m=final.aperture_error_m,
            functional_axis_error_deg=final.axis_error_deg,
            functional_opposition=final.opposition,
            functional_loss_before=task.degradation,
            functional_loss_after=final.degradation,
            functional_predicted_loss=result.predicted_loss,
            functional_predicted_gain=result.predicted_gain,
            functional_recoverable_ratio=result.predicted_recoverable_ratio,
            functional_qp_feasible=result.qp_feasible,
            functional_qp_status=result.qp_status,
            functional_recovery_alpha=result.alpha,
            functional_sqp_iterations=int(
                result.diagnostics.get('sqp_iterations', 0)),
            functional_sqp_iteration_records=result.diagnostics.get(
                'sqp_iteration_records', []),
            functional_hard_satisfied=list(final.hard_satisfied),
            functional_tip_error_base_m=imitation_base.tip_error_m,
            functional_tip_error_final_m=imitation_final.tip_error_m,
            functional_tip_degradation_m=(
                imitation_final.tip_error_m-imitation_base.tip_error_m),
            functional_pose_error_base_deg=imitation_base.pose_error_deg,
            functional_pose_error_final_deg=imitation_final.pose_error_deg,
            functional_pose_degradation_deg=(
                imitation_final.pose_error_deg-imitation_base.pose_error_deg),
            functional_recovery_thumb_radial_displacement_m=float(
                radial_displacement[0]),
            functional_recovery_active_radial_displacement_m=float(
                radial_displacement[1]),
            functional_recovery_thumb_tangential_displacement_m=float(
                tangential_displacement[0]),
            functional_recovery_active_tangential_displacement_m=float(
                tangential_displacement[1]),
            functional_radial_gaps_m=np.asarray(
                final.radial_gaps_m, dtype=float).tolist(),
            functional_minimum_radial_gap_m=float(
                final.minimum_radial_gap_m),
            virtual_object_active=True,
            virtual_object_center_m=next_object.spec.center_m.tolist(),
            virtual_object_thickness_m=2 * next_object.spec.radius_m,
            virtual_object_axis=axis.tolist(),
            delta_recovery=result.delta_recovery.tolist(),
            delta_total=(result.z_final - proposal.z_before).tolist())
        diagnostics.update(self._merge_method_diagnostics(
            result.diagnostics))
        return result, next_object, diagnostics

    def solve(self, mediapipe_keypoints, last_qpos=None):
        proposal = self.propose_step(mediapipe_keypoints, last_qpos)
        next_hysteresis = copy.deepcopy(self.failure_hysteresis)
        next_object = copy.deepcopy(self.live_object_state)
        try:
            result, next_object, diagnostics = self.evaluate_and_recover(
                proposal, next_hysteresis, next_object)
            if not diagnostics:
                diagnostics = dict(
                    functional_recovery_enabled=self.recovery_enabled,
                    functional_recovery_triggered=False,
                    functional_recovery_accepted=False,
                    functional_recovery_reason=result.reason,
                    functional_qp_feasible=result.qp_feasible,
                    functional_qp_status=result.qp_status,
                    functional_recovery_alpha=result.alpha,
                    functional_sqp_iterations=int(
                        result.diagnostics.get('sqp_iterations', 0)),
                    functional_sqp_iteration_records=result.diagnostics.get(
                        'sqp_iteration_records', []),
                    functional_tip_degradation_m=0.0,
                    functional_pose_degradation_deg=0.0,
                    functional_recovery_thumb_radial_displacement_m=0.0,
                    functional_recovery_active_radial_displacement_m=0.0,
                    functional_recovery_thumb_tangential_displacement_m=0.0,
                    functional_recovery_active_tangential_displacement_m=0.0,
                    virtual_object_active=False,
                    delta_recovery=np.zeros(self.num_opt_vars).tolist(),
                    delta_total=(result.z_final-proposal.z_before).tolist())
                diagnostics.update(self._merge_method_diagnostics(
                    result.diagnostics))
            output = self.commit_step(
                proposal, result.z_final, diagnostics)
            self.failure_hysteresis = next_hysteresis
            self.live_object_state = next_object
            return output
        except Exception:
            if self._pending_step is proposal:
                self.discard_step(proposal)
            raise


class HierarchicalApertureRecoveryOptimizer(
        _Recovery):
    """Minimize aperture first, then recover opposition and grasp axis."""

    recovery_config_class = HierarchicalRecoveryConfig

    def __init__(self, config):
        self._recovery_qp_workspaces = OSQPWorkspaceCache()
        recovery = config.get('retarget', {}).get(
            'functional_recovery', {})
        unused = {
            'minimum_recoverable_ratio', 'minimum_predicted_gain',
            'minimum_aperture_improvement_m'} & set(recovery)
        if unused:
            raise ValueError(
                'unused hierarchical recovery settings: '
                + str(sorted(unused)))
        super().__init__(config)

    def _run_recovery(self, proposal, task, limits, linearize_imitation,
                      evaluate_task, evaluate_imitation,
                      evaluate_trial_task=None):
        return recover_hierarchical_function(
            proposal, task, limits, self.recovery_config,
            linearize_imitation, evaluate_task, evaluate_imitation,
            describe_state=self._describe_recovery_state,
            evaluate_trial_task=evaluate_trial_task,
            detailed_logging=self.detailed_recovery_logging,
            solver_cache=self._recovery_qp_workspaces)

    def reset_state(self):
        super().reset_state()
        self._recovery_qp_workspaces.clear()

    def _functional_task_rows(self):
        """Retain axis so Level 2 can optimize opposition and direction."""
        return (0, 1, 2, 3)

    def _update_failure_gate(self, proposal, task, hysteresis, eligible):
        valid_pinch = bool(eligible and proposal.intent.active and task.valid)
        better = False
        streak = 0
        previous_final_error = hysteresis._previous_final_aperture_error
        exited = False
        if not eligible:
            hysteresis.observe_base_against_previous_final(
                task.aperture_error_m, False)
            failure_active = hysteresis.hold()
        elif not hysteresis.active:
            hysteresis.clear_aperture_decrease_streak()
            failure_active = hysteresis.update(task.raw_failure)
        else:
            better, streak, previous_final_error = (
                hysteresis.observe_base_against_previous_final(
                    task.aperture_error_m, valid_pinch))
            if streak >= 3:
                hysteresis.active = False
                hysteresis._fail = 0
                hysteresis._success = 0
                hysteresis.clear_aperture_decrease_streak()
                failure_active = False
                exited = True
            else:
                # Once active, this comparison is the sole exit condition.
                hysteresis._success = 0
                hysteresis._fail = (
                    hysteresis._fail + 1 if task.raw_failure else 0)
                failure_active = True
        return failure_active, dict(
            recovery_exit_base_better_than_previous_final=bool(better),
            recovery_exit_decrease_streak=int(streak),
            recovery_exit_valid_pinch=valid_pinch,
            recovery_exit_base_aperture_error_m=float(task.aperture_error_m),
            recovery_exit_previous_final_aperture_error_m=(
                None if previous_final_error is None
                else float(previous_final_error)),
            recovery_exited_by_base_improvement=exited)

    def _record_failure_gate_output(
            self, proposal, final, hysteresis, eligible):
        valid_pinch = bool(
            eligible and proposal.intent.active and final.valid)
        hysteresis.record_final_aperture_error(
            final.aperture_error_m, valid_pinch)

    def _describe_recovery_state(self, z):
        """Attach named full-joint values and physical/effective limits."""
        qpos = self.expand_to_full_qpos(np.asarray(z, dtype=float))
        physical_limits = np.asarray(self.robot.joint_limits, dtype=float)
        names = list(self.robot.dof_joint_names)
        if len(names) != qpos.size:
            names = [f'joint_{index}' for index in range(qpos.size)]
        effective_lower = np.asarray(
            self.opt_lower_bounds[self.independent_indices], dtype=float)
        effective_upper = np.asarray(
            self.opt_upper_bounds[self.independent_indices], dtype=float)
        return dict(
            full_joint_names=names,
            full_joint_position_rad=qpos.tolist(),
            physical_joint_lower_limit_rad=physical_limits[:, 0].tolist(),
            physical_joint_upper_limit_rad=physical_limits[:, 1].tolist(),
            physical_joint_lower_margin_rad=(
                qpos-physical_limits[:, 0]).tolist(),
            physical_joint_upper_margin_rad=(
                physical_limits[:, 1]-qpos).tolist(),
            independent_joint_names=[
                names[index] if index < len(names) else f'joint_{index}'
                for index in self.independent_indices],
            independent_effective_lower_limit_rad=effective_lower.tolist(),
            independent_effective_upper_limit_rad=effective_upper.tolist())

    def _method_diagnostic_defaults(self):
        return dict(
            hierarchical_final_level=0,
            level1_iterations=0,
            level2_iterations=0,
            hierarchical_iteration_records=[])
