"""QP-based capsule CBF post-projector for retargeted qpos.

This module is intentionally a deployment/safety layer. It minimally modifies a
retargeted command in joint-increment space while enforcing hard linearized
capsule-distance constraints for active inter-finger pairs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize


_FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]
_SEGMENT_NAMES = ["proximal", "middle", "distal"]
_ALWAYS_MONITORED_PAIR_NAMES = [
    ["thumb", "distal", "index", "distal"],
    ["thumb", "distal", "middle", "distal"],
]


class CollisionCBFProjector:
    """Project qpos with hard linearized capsule CBF constraints."""

    def __init__(
        self,
        optimizer: Any,
        *,
        max_delta: float | list[float] | np.ndarray = 0.32,
        d_safe_m: float = 0.005,
        activation_distance_m: float = 0.01,
        capsule_radius_m: float | list[float] | np.ndarray = 0.006,
        gamma: float = 1.0,
        finite_difference_eps: float = 1e-4,
        regularization: float = 1e-6,
        max_pairs: int = 24,
        monitored_pairs: list[list[str]] | None = None,
        full_scan_interval: int = 1,
        cached_pairs: int = 0,
        finger_jacobian_only: bool = True,
        maxiter: int = 40,
        fail_mode: str = "last_safe",
        intentional_pinch_exemption: dict | None = None,
    ):
        self.optimizer = optimizer
        self.independent_indices = np.asarray(optimizer.independent_indices, dtype=np.int64)
        self.lower = np.asarray(optimizer.opt_lower_bounds, dtype=np.float64)[self.independent_indices]
        self.upper = np.asarray(optimizer.opt_upper_bounds, dtype=np.float64)[self.independent_indices]
        self.max_delta = self._normalize_vector(max_delta, len(self.independent_indices), "max_delta")
        self.d_safe_m = float(d_safe_m)
        self.activation_distance_m = float(activation_distance_m)
        self.gamma = float(gamma)
        self.finite_difference_eps = float(finite_difference_eps)
        self.regularization = float(regularization)
        self.max_pairs = int(max_pairs)
        self.full_scan_interval = max(1, int(full_scan_interval))
        self.cached_pairs = max(0, int(cached_pairs))
        self.finger_jacobian_only = bool(finger_jacobian_only)
        self.maxiter = int(maxiter)
        if fail_mode not in {"last_safe", "raw"}:
            raise ValueError("fail_mode must be 'last_safe' or 'raw'")
        self.fail_mode = fail_mode
        exemption = intentional_pinch_exemption or {}
        self.intentional_pinch_exemption_enabled = bool(exemption.get("enabled", False))
        segments = exemption.get("exempt_segments", ["distal"])
        if list(segments) != ["distal"]:
            raise ValueError("intentional pinch exemption only supports exempt_segments: [distal]")
        self._intentional_pinch_active_finger: int | None = None

        self.num_fingers = int(optimizer.num_fingers)
        self.segment_radii = self._normalize_radii(capsule_radius_m)
        self.link_indices, self.link_offsets, self.finger_names = self._build_finger_geometry()
        self.all_segment_pairs = [
            (fi, si, fj, sj)
            for fi in range(self.num_fingers)
            for fj in range(fi + 1, self.num_fingers)
            for si in range(3)
            for sj in range(3)
        ]
        available_fingers = set(self.finger_names)
        applicable_always_monitored_pairs = [
            pair
            for pair in _ALWAYS_MONITORED_PAIR_NAMES
            if pair[0] in available_fingers and pair[2] in available_fingers
        ]
        self.always_monitored_pairs = self._normalize_pair_names(
            applicable_always_monitored_pairs
        )
        self.segment_pairs = self._normalize_monitored_pairs(monitored_pairs)
        self.finger_opt_var_indices = self._build_finger_opt_var_indices()
        self._cached_segment_pairs: list[tuple[int, int, int, int]] = []
        self._frame_count = 0
        self.prev_qpos: np.ndarray | None = None
        self.last_info = self._empty_info()

    @classmethod
    def from_config(cls, optimizer: Any, config: dict | None) -> "CollisionCBFProjector | None":
        config = config or {}
        if not config.get("enabled", False):
            return None
        max_delta = config.get("max_delta", config.get("max_delta_per_frame", 0.32))
        if "max_velocity_rad_s" in config and "max_delta" not in config:
            max_delta = float(config["max_velocity_rad_s"]) * float(config.get("control_dt", 0.01))
        return cls(
            optimizer,
            max_delta=max_delta,
            d_safe_m=config.get("d_safe_m", 0.005),
            activation_distance_m=config.get("activation_distance_m", 0.01),
            capsule_radius_m=config.get("capsule_radius_m", 0.006),
            gamma=config.get("gamma", 1.0),
            finite_difference_eps=config.get("finite_difference_eps", 1e-4),
            regularization=config.get("regularization", 1e-6),
            max_pairs=config.get("max_pairs", 24),
            monitored_pairs=config.get("monitored_pairs"),
            full_scan_interval=config.get("full_scan_interval", 1),
            cached_pairs=config.get("cached_pairs", 0),
            finger_jacobian_only=config.get("finger_jacobian_only", True),
            maxiter=config.get("maxiter", 40),
            fail_mode=config.get("fail_mode", "last_safe"),
            intentional_pinch_exemption=config.get("intentional_pinch_exemption"),
        )

    @staticmethod
    def _normalize_vector(value, size: int, name: str) -> np.ndarray:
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

    def _normalize_radii(self, value) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 0:
            if float(arr) < 0:
                raise ValueError("capsule_radius_m must be non-negative")
            return np.full((self.num_fingers, 3), float(arr), dtype=np.float64)
        if arr.shape != (self.num_fingers, 3):
            raise ValueError(
                f"capsule_radius_m must be scalar or shape ({self.num_fingers}, 3), got {arr.shape}"
            )
        if np.any(arr < 0):
            raise ValueError("capsule_radius_m must be non-negative")
        return arr

    @staticmethod
    def _empty_info() -> dict:
        return {
            "enabled": True,
            "initialized": False,
            "success": True,
            "solver_success": True,
            "active_constraints": 0,
            "candidate_active_pairs": 0,
            "scan_pairs": 0,
            "used_cached_pairs": False,
            "min_clearance_before_m": None,
            "min_clearance_desired_m": None,
            "min_clearance_after_m": None,
            "collision_constraints_satisfied": True,
            "max_abs_delta": 0.0,
            "skipped_reason": "",
            "message": "",
        }

    def _build_finger_geometry(self):
        opt = self.optimizer
        nf = min(
            self.num_fingers,
            len(opt.link1_names),
            len(opt.link3_names),
            len(opt.link4_names),
            len(opt.task_link_names),
        )
        self.num_fingers = nf
        names = (
            list(opt.link1_names)[:nf]
            + list(opt.link3_names)[:nf]
            + list(opt.link4_names)[:nf]
            + list(opt.task_link_names)[:nf]
        )
        offsets = np.concatenate(
            [
                np.zeros((nf, 3), dtype=np.float64),
                np.asarray(opt.link3_offsets, dtype=np.float64)[:nf],
                np.asarray(opt.link4_offsets, dtype=np.float64)[:nf],
                np.asarray(opt.task_offsets, dtype=np.float64)[:nf],
            ],
            axis=0,
        )
        link_indices = [opt.robot.get_link_index(name) for name in names]
        finger_names = [_FINGER_NAMES[fi] for fi in opt.mp_finger_indices[:nf]]
        return link_indices, offsets, finger_names

    def _normalize_pair_names(self, pairs: list[list[str]]) -> list[tuple[int, int, int, int]]:
        finger_to_idx = {name: idx for idx, name in enumerate(self.finger_names)}
        segment_to_idx = {name: idx for idx, name in enumerate(_SEGMENT_NAMES)}
        normalized: list[tuple[int, int, int, int]] = []
        for item in pairs:
            if len(item) != 4:
                raise ValueError(
                    "Each collision_safety.monitored_pairs entry must be "
                    "[finger_a, segment_a, finger_b, segment_b]"
                )
            finger_a, segment_a, finger_b, segment_b = [str(v).lower() for v in item]
            if finger_a not in finger_to_idx:
                raise ValueError(f"Unknown monitored pair finger: {finger_a}")
            if finger_b not in finger_to_idx:
                raise ValueError(f"Unknown monitored pair finger: {finger_b}")
            if segment_a not in segment_to_idx:
                raise ValueError(f"Unknown monitored pair segment: {segment_a}")
            if segment_b not in segment_to_idx:
                raise ValueError(f"Unknown monitored pair segment: {segment_b}")
            fi, fj = finger_to_idx[finger_a], finger_to_idx[finger_b]
            si, sj = segment_to_idx[segment_a], segment_to_idx[segment_b]
            if fi == fj:
                continue
            if fi > fj:
                fi, fj = fj, fi
                si, sj = sj, si
            pair = (fi, si, fj, sj)
            if pair not in normalized:
                normalized.append(pair)
        return normalized

    @staticmethod
    def _append_unique_pairs(
        pairs: list[tuple[int, int, int, int]],
        extra_pairs: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        result = list(pairs)
        for pair in extra_pairs:
            if pair not in result:
                result.append(pair)
        return result

    @staticmethod
    def _append_unique_active(
        active: list[tuple[float, float, tuple[int, int, int, int]]],
        extra_active: list[tuple[float, float, tuple[int, int, int, int]]],
    ) -> list[tuple[float, float, tuple[int, int, int, int]]]:
        result = list(active)
        seen = {item[2] for item in result}
        for item in extra_active:
            if item[2] not in seen:
                result.append(item)
                seen.add(item[2])
        return result

    def _normalize_monitored_pairs(self, pairs: list[list[str]] | None) -> list[tuple[int, int, int, int]]:
        if not pairs:
            return list(self.all_segment_pairs)

        normalized = self._normalize_pair_names(pairs)
        if not normalized:
            raise ValueError("collision_safety.monitored_pairs did not contain any valid inter-finger pairs")
        return self._append_unique_pairs(normalized, self.always_monitored_pairs)

    def _joint_name_by_q_index(self) -> dict[int, str]:
        q_name = {}
        for ji in range(1, self.optimizer.robot.model.njoints):
            joint = self.optimizer.robot.model.joints[ji]
            if joint.nq > 0:
                q_name[int(joint.idx_q)] = str(self.optimizer.robot.model.names[ji]).lower()
        return q_name

    def _build_finger_opt_var_indices(self) -> list[np.ndarray]:
        q_name = self._joint_name_by_q_index()
        patterns = {
            "thumb": ("thumb", "thj", "_th", "th_"),
            "index": ("index", "ffj", "_ff", "ff_", "finger2"),
            "middle": ("middle", "mfj", "_mf", "mf_", "finger3"),
            "ring": ("ring", "rfj", "_rf", "rf_", "finger4"),
            "pinky": ("pinky", "little", "lfj", "_lf", "lf_", "finger5"),
        }
        result: list[np.ndarray] = []
        for finger_name in self.finger_names:
            names = patterns.get(finger_name, (finger_name,))
            opt_indices = [
                opt_i
                for opt_i, q_i in enumerate(self.independent_indices.tolist())
                if any(pattern in q_name.get(int(q_i), "") for pattern in names)
            ]
            result.append(np.asarray(opt_indices, dtype=np.int64))
        return result

    @staticmethod
    def _segment_distance(a0, a1, b0, b1) -> float:
        u = a1 - a0
        v = b1 - b0
        w = a0 - b0
        a = float(np.dot(u, u))
        b = float(np.dot(u, v))
        c = float(np.dot(v, v))
        d = float(np.dot(u, w))
        e = float(np.dot(v, w))
        denom = a * c - b * b
        eps = 1e-12
        if a <= eps and c <= eps:
            return float(np.linalg.norm(a0 - b0))
        if a <= eps:
            t = np.clip(e / c, 0.0, 1.0)
            return float(np.linalg.norm(a0 - (b0 + t * v)))
        if c <= eps:
            s = np.clip(-d / a, 0.0, 1.0)
            return float(np.linalg.norm((a0 + s * u) - b0))
        s = np.clip((b * e - c * d) / denom, 0.0, 1.0) if denom > eps else 0.0
        t = (b * s + e) / c
        if t < 0.0:
            t = 0.0
            s = np.clip(-d / a, 0.0, 1.0)
        elif t > 1.0:
            t = 1.0
            s = np.clip((b - d) / a, 0.0, 1.0)
        return float(np.linalg.norm((a0 + s * u) - (b0 + t * v)))

    def _points(self, qpos: np.ndarray) -> np.ndarray:
        points = self.optimizer.robot.compute_points_batch(qpos, self.link_indices, self.link_offsets)
        return points.reshape(4, self.num_fingers, 3).transpose(1, 0, 2)

    def _pair_clearance_from_points(self, points: np.ndarray, pair: tuple[int, int, int, int]) -> float:
        fi, si, fj, sj = pair
        # 两条 capsule centerline 的最短距离
        dist = self._segment_distance(points[fi, si], points[fi, si + 1], points[fj, sj], points[fj, sj + 1])
        # d(q) = segment_distance(q) - r_A - r_B
        return dist - self.segment_radii[fi, si] - self.segment_radii[fj, sj]

    def _pair_clearance(self, qpos: np.ndarray, pair: tuple[int, int, int, int]) -> float:
        return self._pair_clearance_from_points(self._points(qpos), pair)

    def _all_clearances(self, qpos: np.ndarray) -> list[tuple[float, tuple[int, int, int, int]]]:
        points = self._points(qpos)
        pairs = self._pairs_after_intentional_pinch_exemption(self.segment_pairs)
        return [(self._pair_clearance_from_points(points, pair), pair) for pair in pairs]

    def set_intentional_pinch_active_finger(self, finger_index: int | None) -> None:
        """Set the human active pinch finger (0=index, ..., 3=pinky)."""
        if finger_index is None:
            self._intentional_pinch_active_finger = None
            return
        finger_index = int(finger_index)
        if not 0 <= finger_index < self.num_fingers - 1:
            raise ValueError(f"active pinch finger must be in [0, {self.num_fingers - 2}]")
        self._intentional_pinch_active_finger = finger_index

    def _intentional_pinch_exempted_pair(self) -> tuple[int, int, int, int] | None:
        if not self.intentional_pinch_exemption_enabled or self._intentional_pinch_active_finger is None:
            return None
        # Robot finger zero is thumb; human active index zero maps to robot index one.
        return (0, 2, self._intentional_pinch_active_finger + 1, 2)

    def _pairs_after_intentional_pinch_exemption(self, pairs):
        exempted = self._intentional_pinch_exempted_pair()
        if exempted is None:
            return list(pairs)
        return [pair for pair in pairs if pair != exempted]

    def _scan_pairs_for_frame(self) -> tuple[list[tuple[int, int, int, int]], bool]:
        use_cache = (
            self.cached_pairs > 0
            and self._cached_segment_pairs
            and self.full_scan_interval > 1
            and (self._frame_count % self.full_scan_interval) != 0
        )
        if use_cache:
            pairs = self._append_unique_pairs(self._cached_segment_pairs, self.always_monitored_pairs)
        else:
            pairs = list(self.segment_pairs)
        return self._pairs_after_intentional_pinch_exemption(pairs), use_cache

    def _all_clearances_for_pairs(
        self,
        qpos: np.ndarray,
        pairs: list[tuple[int, int, int, int]],
    ) -> list[tuple[float, tuple[int, int, int, int]]]:
        points = self._points(qpos)
        return [(self._pair_clearance_from_points(points, pair), pair) for pair in pairs]

    def _active_constraints(self, q_prev: np.ndarray, q_des: np.ndarray):
        scan_pairs, used_cached_pairs = self._scan_pairs_for_frame()
        prev_clearances = dict((pair, clearance) for clearance, pair in self._all_clearances_for_pairs(q_prev, scan_pairs))
        des_clearances = dict((pair, clearance) for clearance, pair in self._all_clearances_for_pairs(q_des, scan_pairs))
        ranked = [
            (min(prev_clearances[pair], des_clearances[pair]), pair)
            for pair in scan_pairs
        ]
        ranked.sort(key=lambda item: item[0])
        if self.cached_pairs > 0:
            self._cached_segment_pairs = [pair for _, pair in ranked[: self.cached_pairs]]
        active = [
            (prev_clearances[pair], des_clearances[pair], pair)
            for clearance, pair in ranked
            if clearance <= self.activation_distance_m
        ]
        if self.max_pairs > 0:
            pinned_active = [item for item in active if item[2] in self.always_monitored_pairs]
            other_active = [item for item in active if item[2] not in self.always_monitored_pairs]
            active = self._append_unique_active(pinned_active, other_active)[: self.max_pairs]
        min_prev_clearance = min(prev_clearances.values()) if prev_clearances else float("inf")
        min_des_clearance = min(des_clearances.values()) if des_clearances else float("inf")
        return min_prev_clearance, min_des_clearance, active, len(scan_pairs), used_cached_pairs

    def _jacobian_opt_indices_for_pair(self, pair: tuple[int, int, int, int]) -> np.ndarray:
        if not self.finger_jacobian_only:
            return np.arange(self.independent_indices.size, dtype=np.int64)
        fi, _, fj, _ = pair
        opt_indices = np.unique(np.concatenate([self.finger_opt_var_indices[fi], self.finger_opt_var_indices[fj]]))
        if opt_indices.size == 0:
            return np.arange(self.independent_indices.size, dtype=np.int64)
        return opt_indices.astype(np.int64)

    def _finite_difference_jacobian(self, q_prev_ind: np.ndarray, pair: tuple[int, int, int, int]) -> np.ndarray:
        jac = np.zeros_like(q_prev_ind)
        eps = self.finite_difference_eps
        for i in self._jacobian_opt_indices_for_pair(pair):
            plus = q_prev_ind.copy()
            minus = q_prev_ind.copy()
            plus[i] += eps
            minus[i] -= eps
            q_plus = self.optimizer.expand_to_full_qpos(plus)
            q_minus = self.optimizer.expand_to_full_qpos(minus)
            jac[i] = (self._pair_clearance(q_plus, pair) - self._pair_clearance(q_minus, pair)) / (2.0 * eps)
        return jac

    def reset(self):
        self.prev_qpos = None
        self._cached_segment_pairs = []
        self._frame_count = 0
        self._intentional_pinch_active_finger = None
        self.last_info = self._empty_info()

    def project(self, q_des: np.ndarray) -> np.ndarray:
        q_des = np.asarray(q_des, dtype=np.float64)
        if q_des.shape != (self.optimizer.num_joints,):
            raise ValueError(f"Expected q_des shape ({self.optimizer.num_joints},), got {q_des.shape}")

        q_des_ind = np.clip(q_des[self.independent_indices], self.lower, self.upper)
        if self.prev_qpos is None:
            q_safe = self.optimizer.expand_to_full_qpos(q_des_ind).astype(np.float32)
            self.prev_qpos = q_safe.astype(np.float64)
            min_after = min((c for c, _ in self._all_clearances(self.prev_qpos)), default=float("inf"))
            self.last_info = self._empty_info()
            self.last_info.update(
                {
                    "initialized": True,
                    "min_clearance_after_m": float(min_after),
                }
            )
            return q_safe

        q_prev = self.prev_qpos
        q_prev_ind = q_prev[self.independent_indices]
        q_des_full = self.optimizer.expand_to_full_qpos(q_des_ind)
        self._frame_count += 1
        min_before, min_desired, active, scan_pairs_count, used_cached_pairs = self._active_constraints(q_prev, q_des_full)

        if not active:
            q_safe = q_des_full.astype(np.float32)
            self.prev_qpos = q_safe.astype(np.float64)
            self.last_info = {
                "enabled": True,
                "initialized": True,
                "success": True,
                "solver_success": True,
                "active_constraints": 0,
                "candidate_active_pairs": 0,
                "scan_pairs": scan_pairs_count,
                "used_cached_pairs": bool(used_cached_pairs),
                "min_clearance_before_m": float(min_before),
                "min_clearance_desired_m": float(min_desired),
                "min_clearance_after_m": float(min_desired),
                "collision_constraints_satisfied": True,
                "max_abs_delta": 0.0,
                "skipped_reason": "no_active_pairs",
                "message": "",
            }
            return q_safe

        violating = [
            (prev_clearance, des_clearance, pair)
            for prev_clearance, des_clearance, pair in active
            if des_clearance < self.d_safe_m
        ]
        if not violating:
            q_safe = q_des_full.astype(np.float32)
            self.prev_qpos = q_safe.astype(np.float64)
            self.last_info = {
                "enabled": True,
                "initialized": True,
                "success": True,
                "solver_success": True,
                "active_constraints": 0,
                "candidate_active_pairs": len(active),
                "scan_pairs": scan_pairs_count,
                "used_cached_pairs": bool(used_cached_pairs),
                "min_clearance_before_m": float(min_before),
                "min_clearance_desired_m": float(min_desired),
                "min_clearance_after_m": float(min_desired),
                "collision_constraints_satisfied": True,
                "max_abs_delta": 0.0,
                "skipped_reason": "desired_safe",
                "message": "",
            }
            return q_safe

        violating.sort(key=lambda item: item[1])
        solve_pairs = violating[:1]

        # delta_des = q_des_ind - q_prev_ind
        delta_des = q_des_ind - q_prev_ind
        # q_min - q_prev <= Δq <= q_max - q_prev
        # -Δq_max <= Δq <= Δq_max
        lower_delta = np.maximum(self.lower - q_prev_ind, -self.max_delta)
        upper_delta = np.minimum(self.upper - q_prev_ind, self.max_delta)
        x0 = np.clip(delta_des, lower_delta, upper_delta)

        constraints = []
        # J_d(q_prev) Δq + γ(d(q_prev) - d_safe) >= 0 即：J_d(q_prev) Δq >= -γ(d(q_prev) - d_safe)
        for clearance, _, pair in solve_pairs:
            h = clearance - self.d_safe_m
            jac = self._finite_difference_jacobian(q_prev_ind, pair)
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda delta, jac=jac, h=h: float(np.dot(jac, delta) + self.gamma * h),
                    "jac": lambda delta, jac=jac, h=h: jac,
                }
            )

        # min_{Δq} ||Δq - Δq_des||²
        def objective(delta):
            err = delta - delta_des
            return float(np.dot(err, err))

        # 梯度
        def objective_grad(delta):
            return 2.0 * (delta - delta_des)

        result = minimize(
            objective,
            x0,
            jac=objective_grad,
            bounds=list(zip(lower_delta, upper_delta)),
            constraints=constraints,
            method="SLSQP",
            options={"maxiter": self.maxiter, "ftol": 1e-8, "disp": False},
        )
        solver_success = bool(result.success)
        if solver_success:
            delta = np.asarray(result.x, dtype=np.float64)
            q_safe_ind = np.clip(q_prev_ind + delta, self.lower, self.upper)
            q_safe = self.optimizer.expand_to_full_qpos(q_safe_ind).astype(np.float32)
        elif self.fail_mode == "last_safe":
            delta = np.zeros_like(delta_des)
            q_safe = q_prev.astype(np.float32)
        else:
            delta = x0
            q_safe = self.optimizer.expand_to_full_qpos(q_prev_ind + delta).astype(np.float32)

        min_after = min((c for c, _ in self._all_clearances(q_safe.astype(np.float64))), default=float("inf"))
        satisfied = True
        for constraint in constraints:
            if constraint["fun"](delta) < -1e-7:
                satisfied = False
                break

        self.prev_qpos = q_safe.astype(np.float64)
        self.last_info = {
            "enabled": True,
            "initialized": True,
            "success": bool(solver_success and satisfied),
            "solver_success": solver_success,
            "active_constraints": len(solve_pairs),
            "candidate_active_pairs": len(active),
            "scan_pairs": scan_pairs_count,
            "used_cached_pairs": bool(used_cached_pairs),
            "min_clearance_before_m": float(min_before),
            "min_clearance_desired_m": float(min_desired),
            "min_clearance_after_m": float(min_after),
            "collision_constraints_satisfied": bool(satisfied),
            "max_abs_delta": float(np.max(np.abs(delta))) if delta.size else 0.0,
            "skipped_reason": "",
            "message": str(getattr(result, "message", "")),
        }
        return q_safe

    def get_last_info(self) -> dict:
        result = dict(self.last_info)
        exempted = self._intentional_pinch_exempted_pair()
        result.update({
            "intentional_pinch_exemption_active": exempted is not None,
            "intentional_pinch_exempted_pair": (
                None if exempted is None else "thumb-distal:" + self.finger_names[exempted[2]] + "-distal"
            ),
        })
        return result


__all__ = ["CollisionCBFProjector"]
