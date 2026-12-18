"""Contact-pose QP and aperture-first two-level recovery."""
from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import osqp
from scipy import sparse


@dataclass(frozen=True)
class HierarchicalQPResult:
    delta_z: np.ndarray
    achieved_functional_motion: np.ndarray
    level1_status: str
    level2_status: str
    success: bool
    used_fallback: bool
    command_source: str = "complete"
    level1_iterations: int = 0
    level2_iterations: int = 0
    level1_ms: float = 0.0
    level2_ms: float = 0.0


class OSQPHierarchySolver:
    def __init__(self):
        self._flat_warm = None

    def reset(self):
        self._flat_warm = None

    @staticmethod
    def _run(P, q, A, lower, upper, warm):
        solver = osqp.OSQP()
        solver.setup(P=sparse.triu(sparse.csc_matrix(P), format="csc"), q=np.asarray(q),
                     A=sparse.csc_matrix(A), l=np.asarray(lower), u=np.asarray(upper),
                     verbose=False, polishing=False, eps_abs=1e-7, eps_rel=1e-7,
                     max_iter=4000)
        if warm is not None and np.asarray(warm).shape == np.asarray(q).shape:
            solver.warm_start(x=np.asarray(warm))
        start = time.perf_counter(); result = solver.solve(raise_error=False)
        elapsed = (time.perf_counter() - start) * 1000.0
        return result, result.info.status_val in (1, 2) and result.x is not None, elapsed

    def solve_flat(self, z, lower, upper, jacobian, error, previous_delta,
                   functional_regularization=0.0, temporal_regularization=0.0):
        """Solve one fixed-weight joint objective with causal temporal smoothing."""
        z = np.asarray(z, float).reshape(-1); n = z.size
        lower = np.asarray(lower, float).reshape(n); upper = np.asarray(upper, float).reshape(n)
        jacobian = np.asarray(jacobian, float).reshape((-1, n)); error = np.asarray(error, float).reshape(-1)
        previous = np.asarray(previous_delta, float).reshape(n)
        if jacobian.shape[0] != error.size or np.any(lower > upper):
            raise ValueError("invalid flat QP dimensions or bounds")
        if functional_regularization < 0.0 or temporal_regularization < 0.0:
            raise ValueError("flat QP regularization must be non-negative")
        if not np.isfinite(np.concatenate((z, lower, upper, jacobian.ravel(), error, previous))).all():
            raise ValueError("flat QP inputs must be finite")
        eye = np.eye(n)
        P = jacobian.T @ jacobian + (functional_regularization + temporal_regularization) * eye
        q = -jacobian.T @ error - temporal_regularization * previous
        result, ok, elapsed = self._run(P, q, eye, lower, upper, self._flat_warm)
        if not ok or not np.isfinite(result.x).all():
            safe = np.clip(previous, lower, upper)
            return HierarchicalQPResult(safe, jacobian @ safe, result.info.status, "disabled", False, True,
                                        "hold", int(result.info.iter), 0, elapsed, 0.0)
        delta = np.asarray(result.x)
        self._flat_warm = delta.copy()
        return HierarchicalQPResult(delta, jacobian @ delta, result.info.status, "disabled", True, False,
                                    "flat_joint_objective", int(result.info.iter), 0, elapsed, 0.0)

@dataclass(frozen=True)
class ImitationEvaluation:
    tip_error_m: float;pose_error_deg: float


@dataclass(frozen=True)
class ImitationLinearization:
    tip_jacobian: np.ndarray
    pose_jacobian: np.ndarray
    tip_offset: np.ndarray | None = None
    pose_offset: np.ndarray | None = None


@dataclass(frozen=True)
class RecoveryConfig:
    minimum_recoverable_ratio: float = 0.1
    minimum_predicted_gain: float = 1e-6
    lambda_recovery: float = 0.01
    max_recovery_delta_rad: float = 0.02
    tip_linear_budget_m: float = 0.005
    pose_linear_budget_deg: float = 2.0
    tip_degradation_tolerance_m: float = 0.005
    pose_degradation_tolerance_deg: float = 2.0
    minimum_aperture_improvement_m: float = 0.001
    maximum_sqp_iterations: int = 3
    improvement_tolerance: float = 1e-6
    backtracking_factor: float = 0.5
    minimum_alpha: float = 0.03125

    def __post_init__(self):
        values = np.array([
            self.minimum_recoverable_ratio, self.minimum_predicted_gain,
            self.lambda_recovery, self.max_recovery_delta_rad,
            self.tip_linear_budget_m, self.pose_linear_budget_deg,
            self.tip_degradation_tolerance_m,
            self.pose_degradation_tolerance_deg,
            self.minimum_aperture_improvement_m,
            self.improvement_tolerance,
            self.backtracking_factor, self.minimum_alpha,
        ], dtype=float)
        if (not np.isfinite(values).all() or np.any(values < 0)
                or self.minimum_recoverable_ratio > 1
                or self.lambda_recovery <= 0
                or self.max_recovery_delta_rad <= 0
                or isinstance(self.maximum_sqp_iterations, bool)
                or not isinstance(self.maximum_sqp_iterations, (int, np.integer))
                or not 1 <= self.maximum_sqp_iterations <= 3
                or not 0 < self.backtracking_factor < 1
                or not 0 < self.minimum_alpha <= 1):
            raise ValueError('invalid protected functional recovery settings')


@dataclass(frozen=True)
class RecoveryResult:
    accepted: bool
    z_final: np.ndarray
    delta_recovery: np.ndarray
    alpha: float
    reason: str
    predicted_loss: float = float('nan')
    predicted_gain: float = float('nan')
    predicted_recoverable_ratio: float = float('nan')
    qp_feasible: bool = False
    qp_status: str = 'not_run'
    diagnostics: dict = field(default_factory=dict)


def decompose_tip_displacements(before, after, center):
    """Return signed radial and tangential tip displacement magnitudes.

    The surface normal is evaluated at ``before``.  Negative radial values
    move toward the sphere interior; positive values move away from it.
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    center = np.asarray(center, dtype=float)
    if (before.shape != (2, 3) or after.shape != (2, 3)
            or center.shape != (3,)
            or not np.isfinite(np.r_[before.ravel(), after.ravel(), center]).all()):
        raise ValueError('tip displacement geometry must be finite 2x3 points and center[3]')
    offsets = before - center
    lengths = np.linalg.norm(offsets, axis=1)
    if np.any(lengths <= 1e-12):
        raise ValueError('surface normal is undefined at the sphere center')
    normals = offsets / lengths[:, None]
    displacement = after - before
    radial = np.sum(normals * displacement, axis=1)
    tangential = np.linalg.norm(displacement - radial[:, None] * normals, axis=1)
    return radial, tangential


def _append_rows(matrix, lower, upper, rows, lo, hi):
    rows = np.asarray(rows, dtype=float)
    if rows.size == 0:
        return matrix, lower, upper
    return (sparse.vstack([matrix, sparse.csc_matrix(rows)], format='csc'),
            np.r_[lower, np.broadcast_to(lo, rows.shape[0])],
            np.r_[upper, np.broadcast_to(hi, rows.shape[0])])


class OSQPWorkspaceCache:
    """Reuse OSQP setup while a problem's sparse structure is unchanged."""

    def __init__(self):
        self._workspaces = {}
        self.setup_count = 0
        self.update_count = 0

    @staticmethod
    def _matrix(value):
        matrix = sparse.csc_matrix(value)
        matrix.sort_indices()
        return matrix

    @staticmethod
    def _key(p, a):
        return (p.shape, p.indptr.tobytes(), p.indices.tobytes(),
                a.shape, a.indptr.tobytes(), a.indices.tobytes())

    def solve(self, p, q, a, lower, upper):
        p = sparse.triu(self._matrix(p), format='csc')
        a = self._matrix(a)
        key = self._key(p, a)
        solver = self._workspaces.get(key)
        if solver is None:
            solver = osqp.OSQP()
            solver.setup(
                P=p, q=np.asarray(q), A=a,
                l=np.asarray(lower), u=np.asarray(upper), verbose=False,
                polishing=False, eps_abs=1e-8, eps_rel=1e-8,
                max_iter=10000)
            self._workspaces[key] = solver
            self.setup_count += 1
        else:
            solver.update(Px=p.data, q=np.asarray(q), Ax=a.data,
                          l=np.asarray(lower), u=np.asarray(upper))
            self.update_count += 1
        return solver.solve(raise_error=False)

    def clear(self):
        self._workspaces.clear()
        self.setup_count = 0
        self.update_count = 0


@dataclass(frozen=True)
class HierarchicalRecoveryConfig(RecoveryConfig):
    level2_aperture_allowance_m: float = 0.001

    def __post_init__(self):
        super().__post_init__()
        if (not np.isfinite(self.level2_aperture_allowance_m)
                or self.level2_aperture_allowance_m < 0):
            raise ValueError('invalid hierarchical aperture allowance')


def recover_hierarchical_function(
        proposal, base, limits, config, imitation_linearization,
        evaluate_task, evaluate_imitation, describe_state=None,
        evaluate_trial_task=None, detailed_logging=True,
        solver_cache=None):
    """Use one aperture QP, then opposition/axis QPs within 1 mm."""
    z_base = np.asarray(proposal.z_base, dtype=float)
    zmin, zmax, max_delta = (np.asarray(limits[0], dtype=float),
                             np.asarray(limits[1], dtype=float),
                             float(limits[2]))
    n = z_base.size
    linearize_imitation = (imitation_linearization
                           if callable(imitation_linearization)
                           else lambda _z: imitation_linearization)
    evaluate_trial_task = (
        evaluate_task if detailed_logging or evaluate_trial_task is None
        else evaluate_trial_task)
    solver_cache = solver_cache or OSQPWorkspaceCache()
    base_imitation = evaluate_imitation(z_base)

    def make_result(accepted, z_final, reason, final_level, records,
                    qp_status='not_run', chosen_alpha=0.0):
        z_final = np.asarray(z_final, dtype=float)
        diagnostics = dict(
            hierarchical_final_level=int(final_level),
            hierarchical_output_module={0: 'base', 1: 'level1', 2: 'level2'}[
                int(final_level)],
            hierarchical_iteration_records=records)
        for level in (1, 2):
            level_records = [r for r in records if r['level'] == level]
            accepted_reason = f'level{level}_advanced'
            accepted_candidates = sum(
                trial.get('reason') == accepted_reason
                for record in level_records for trial in record['trials'])
            candidate_trials = sum(
                len(record['trials']) for record in level_records)
            diagnostics.update({
                f'level{level}_iterations': len(level_records),
                f'level{level}_qp_attempts': len(level_records),
                f'level{level}_qp_failures': sum(
                    record.get('qp_status') not in
                    ('solved', 'solved inaccurate')
                    for record in level_records),
                f'level{level}_candidate_trials': candidate_trials,
                f'level{level}_accepted_candidates': accepted_candidates,
                f'level{level}_rejected_candidates': (
                    candidate_trials-accepted_candidates),
                f'level{level}_had_accepted_step': bool(accepted_candidates),
            })
        return RecoveryResult(
            accepted=accepted, z_final=z_final.copy(),
            delta_recovery=(z_final-z_base if accepted else np.zeros(n)),
            alpha=float(chosen_alpha) if accepted else 0.0, reason=reason,
            qp_feasible=qp_status in ('solved', 'solved inaccurate'),
            qp_status=qp_status,
            diagnostics=diagnostics)

    if not base.valid:
        return make_result(False, z_base, base.reason, 0, [])

    def cumulative_bounds(z):
        accumulated = z-z_base
        return (
            np.maximum.reduce([
                zmin-z,
                -max_delta-(z-np.asarray(proposal.z_before, dtype=float)),
                -config.max_recovery_delta_rad-accumulated]),
            np.minimum.reduce([
                zmax-z,
                max_delta-(z-np.asarray(proposal.z_before, dtype=float)),
                config.max_recovery_delta_rad-accumulated]))

    def bounded_candidate(z, delta, alpha):
        """Project solver-tolerance residue back onto cumulative bounds."""
        lower_delta, upper_delta = cumulative_bounds(z)
        return np.clip(z+alpha*delta, z+lower_delta, z+upper_delta)

    def solve_step(z, task, objective_residual, objective_jacobian,
                   aperture_limit=None):
        lo, hi = cumulative_bounds(z)
        j = np.asarray(objective_jacobian, dtype=float)
        r = np.asarray(objective_residual, dtype=float).reshape(-1)
        linear = linearize_imitation(z)
        tip_j = np.asarray(linear.tip_jacobian, dtype=float)
        pose_j = np.asarray(linear.pose_jacobian, dtype=float)
        accumulated = z-z_base
        tip_offset = (tip_j@accumulated if linear.tip_offset is None
                      else np.asarray(linear.tip_offset, dtype=float))
        pose_offset = (pose_j@accumulated if linear.pose_offset is None
                       else np.asarray(linear.pose_offset, dtype=float))
        valid = (j.shape == (r.size, n)
                 and tip_j.ndim == 2 and tip_j.shape[1] == n
                 and pose_j.ndim == 2 and pose_j.shape[1] == n
                 and tip_offset.shape == (tip_j.shape[0],)
                 and pose_offset.shape == (pose_j.shape[0],)
                 and np.isfinite(np.r_[lo, hi, r, j.ravel(), tip_j.ravel(),
                                       pose_j.ravel(), tip_offset,
                                       pose_offset]).all()
                 and not np.any(lo > hi))
        if not valid:
            return None, 'invalid_linearization'
        a = sparse.eye(n, format='csc')
        lower, upper = lo.copy(), hi.copy()
        tip_budget = config.tip_linear_budget_m/np.sqrt(3.)
        a, lower, upper = _append_rows(
            a, lower, upper, tip_j,
            -tip_budget-tip_offset, tip_budget-tip_offset)
        pose_budget = float(np.sin(np.deg2rad(
            config.pose_linear_budget_deg))/np.sqrt(3.))
        a, lower, upper = _append_rows(
            a, lower, upper, pose_j,
            -pose_budget-pose_offset, pose_budget-pose_offset)
        if aperture_limit is not None:
            aperture_j = np.asarray(task.aperture_jacobian,
                                    dtype=float).reshape(1, -1)
            signed = float(task.signed_aperture_error_m)
            a, lower, upper = _append_rows(
                a, lower, upper, aperture_j,
                -aperture_limit-signed, aperture_limit-signed)
        try:
            solved = solver_cache.solve(
                j.T@j+config.lambda_recovery*np.eye(n), j.T@r,
                a, lower, upper)
        except (ValueError, osqp.OSQPException):
            return None, 'failed'
        if solved.info.status_val not in (1, 2) or solved.x is None:
            return None, str(solved.info.status)
        return np.asarray(solved.x, dtype=float), str(solved.info.status)

    def exact_budget(candidate):
        imitation = evaluate_imitation(candidate)
        tip_ok = (np.isfinite(imitation.tip_error_m)
                  and imitation.tip_error_m <= base_imitation.tip_error_m
                  + config.tip_degradation_tolerance_m)
        pose_ok = (np.isfinite(imitation.pose_error_deg)
                   and imitation.pose_error_deg <= base_imitation.pose_error_deg
                   + config.pose_degradation_tolerance_deg)
        return imitation, bool(tip_ok and pose_ok), bool(tip_ok), bool(pose_ok)

    def task_snapshot(task):
        fields = (
            'center_error_m', 'center_limit_m', 'aperture_error_m',
            'signed_aperture_error_m', 'aperture_limit_m', 'opposition',
            'opposition_limit', 'axis_error_deg', 'axis_limit_rad',
            'degradation', 'hard_satisfied')
        snapshot = {}
        for name in fields:
            value = getattr(task, name, None)
            if value is None:
                snapshot[name] = None
            elif name == 'hard_satisfied':
                snapshot[name] = list(value)
            else:
                value = float(value)
                snapshot[name] = value if np.isfinite(value) else None
        residual = getattr(task, 'residual', None)
        if residual is not None:
            snapshot['residual'] = np.asarray(
                residual, dtype=float).tolist()
        if detailed_logging:
            jacobian = getattr(task, 'jacobian', None)
            if jacobian is not None:
                jacobian = np.asarray(jacobian, dtype=float)
                snapshot['jacobian_row_norms'] = np.linalg.norm(
                    jacobian, axis=1).tolist()
        return snapshot

    def state_snapshot(z):
        if not detailed_logging:
            return None
        z = np.asarray(z, dtype=float)
        state = dict(
            independent_position_rad=z.tolist(),
            independent_lower_limit_rad=zmin.tolist(),
            independent_upper_limit_rad=zmax.tolist(),
            independent_lower_margin_rad=(z-zmin).tolist(),
            independent_upper_margin_rad=(zmax-z).tolist())
        if describe_state is not None:
            state.update(describe_state(z))
        return state

    def qp_activity(z, delta):
        candidate = np.asarray(z, dtype=float) + np.asarray(delta, dtype=float)
        state = state_snapshot(candidate)
        names = state.get('independent_joint_names',
                          [f'z_{i}' for i in range(n)])
        activity = dict(
            joint_lower=[names[i] for i in range(n)
                         if candidate[i]-zmin[i] <= 1e-6],
            joint_upper=[names[i] for i in range(n)
                         if zmax[i]-candidate[i] <= 1e-6],
            total_step=[names[i] for i in range(n)
                        if max_delta-abs(candidate[i]
                                        - proposal.z_before[i]) <= 1e-6],
            recovery_step=[names[i] for i in range(n)
                           if config.max_recovery_delta_rad
                           - abs(candidate[i]-z_base[i]) <= 1e-6])
        linear = linearize_imitation(z)
        accumulated = np.asarray(z, dtype=float)-z_base
        tip_offset = (linear.tip_jacobian@accumulated
                      if linear.tip_offset is None
                      else np.asarray(linear.tip_offset, dtype=float))
        pose_offset = (linear.pose_jacobian@accumulated
                       if linear.pose_offset is None
                       else np.asarray(linear.pose_offset, dtype=float))
        tip_change = (np.asarray(linear.tip_jacobian)@delta+tip_offset)
        pose_change = (np.asarray(linear.pose_jacobian)@delta+pose_offset)
        if tip_change.size % 3 == 0:
            tip_change_norms = np.linalg.norm(tip_change.reshape(-1, 3), axis=1)
        else:
            tip_change_norms = np.asarray([np.linalg.norm(tip_change)])
        if pose_change.size % 3 == 0:
            pose_chords = np.linalg.norm(pose_change.reshape(-1, 3), axis=1)
            pose_change_deg = np.degrees(2*np.arcsin(
                np.clip(pose_chords/2., 0., 1.)))
        else:
            pose_change_deg = np.degrees(np.arcsin(np.clip(
                np.abs(pose_change), 0., 1.)))
        activity.update(
            linearized_tip_max_displacement_m=(
                float(np.max(tip_change_norms))
                if tip_change_norms.size else 0.),
            linearized_pose_max_displacement_deg=(
                float(np.max(pose_change_deg))
                if pose_change_deg.size else 0.),
            tip_linear_budget_m=float(config.tip_linear_budget_m),
            pose_linear_budget_deg=float(config.pose_linear_budget_deg))
        return activity

    records = []
    last_status = 'not_run'
    z = z_base.copy()
    best_level1_z = z_base.copy()
    best_aperture = float(base.aperture_error_m)
    best_level1_status = 'not_run'
    best_level1_alpha = 0.0
    # Level 1 intentionally uses one linearization and one QP. Backtracking
    # below only tests scaled versions of that same QP solution.
    for iteration in range(1):
        task = base if iteration == 0 else evaluate_task(z)
        delta, last_status = solve_step(
            z, task,
            np.array([float(task.signed_aperture_error_m)]),
            np.asarray(task.aperture_jacobian, dtype=float).reshape(1, -1))
        record = dict(
            level=1, iteration=iteration+1, qp_status=last_status,
            task_before=task_snapshot(task), trials=[])
        if detailed_logging:
            record['state_before'] = state_snapshot(z)
        records.append(record)
        if delta is None:
            break
        if detailed_logging:
            record['qp_delta_rad'] = delta.tolist()
            record['qp_candidate_independent_position_rad'] = (
                z+delta).tolist()
            record['qp_candidate_lower_margin_rad'] = (
                z+delta-zmin).tolist()
            record['qp_candidate_upper_margin_rad'] = (
                zmax-z-delta).tolist()
            record['qp_constraint_activity'] = qp_activity(z, delta)
        advanced = False
        alpha = 1.0
        while alpha+1e-15 >= config.minimum_alpha:
            candidate = bounded_candidate(z, delta, alpha)
            trial = evaluate_trial_task(candidate)
            imitation, budget_ok, tip_ok, pose_ok = exact_budget(candidate)
            reason = 'invalid_task' if not trial.valid else (
                'imitation_budget_exceeded' if not budget_ok else
                'aperture_not_improved')
            if (trial.valid and budget_ok and trial.aperture_error_m
                    < task.aperture_error_m-1e-9):
                reason = 'level1_advanced'
                z = candidate
                advanced = True
                if trial.aperture_error_m < best_aperture:
                    best_aperture = float(trial.aperture_error_m)
                    best_level1_z = candidate.copy()
                    best_level1_status = last_status
                    best_level1_alpha = alpha
            trial_record = dict(
                alpha=alpha, reason=reason,
                task_after=task_snapshot(trial),
                imitation_tip_error_m=float(imitation.tip_error_m),
                imitation_pose_error_deg=float(imitation.pose_error_deg),
                imitation_tip_budget_ok=tip_ok,
                imitation_pose_budget_ok=pose_ok,
                aperture_error_m=float(trial.aperture_error_m))
            if detailed_logging:
                trial_record['state_after'] = state_snapshot(candidate)
            record['trials'].append(trial_record)
            if advanced:
                break
            alpha *= config.backtracking_factor
        if not advanced:
            break

    if best_aperture >= float(base.aperture_error_m)-1e-9:
        return make_result(False, z_base, 'level1_no_improvement', 0,
                           records, last_status)

    level1_task = evaluate_task(best_level1_z)
    level2_limit = best_aperture+config.level2_aperture_allowance_m
    z = best_level1_z.copy()
    best_level2_z = z.copy()
    level2_rows = np.array([2, 3])
    best_level2_loss = float(np.square(
        level1_task.residual[level2_rows]).sum())
    level2_improved = False
    best_level2_status = 'not_run'
    best_level2_alpha = 0.0
    for iteration in range(config.maximum_sqp_iterations):
        task = level1_task if iteration == 0 else evaluate_task(z)
        rows = np.asarray(task.residual[level2_rows], dtype=float)
        jacobian = np.asarray(task.jacobian[level2_rows], dtype=float)
        delta, last_status = solve_step(
            z, task, rows, jacobian, aperture_limit=level2_limit)
        record = dict(
            level=2, iteration=iteration+1, qp_status=last_status,
            task_before=task_snapshot(task),
            aperture_limit_m=float(level2_limit), trials=[])
        if detailed_logging:
            record['state_before'] = state_snapshot(z)
        records.append(record)
        if delta is None:
            break
        if detailed_logging:
            record['qp_delta_rad'] = delta.tolist()
            record['qp_candidate_independent_position_rad'] = (
                z+delta).tolist()
            record['qp_candidate_lower_margin_rad'] = (
                z+delta-zmin).tolist()
            record['qp_candidate_upper_margin_rad'] = (
                zmax-z-delta).tolist()
            record['qp_constraint_activity'] = qp_activity(z, delta)
        current_loss = float(rows@rows)
        advanced = False
        alpha = 1.0
        while alpha+1e-15 >= config.minimum_alpha:
            candidate = bounded_candidate(z, delta, alpha)
            trial = evaluate_trial_task(candidate)
            trial_loss = float(np.square(
                trial.residual[level2_rows]).sum())
            imitation, budget_ok, tip_ok, pose_ok = exact_budget(candidate)
            reason = 'invalid_task' if not trial.valid else (
                'imitation_budget_exceeded' if not budget_ok else
                'aperture_allowance_exceeded'
                if trial.aperture_error_m > level2_limit+1e-9 else
                'opposition_axis_not_improved')
            if (trial.valid and budget_ok
                    and trial.aperture_error_m <= level2_limit+1e-9
                    and trial_loss
                    < current_loss-config.improvement_tolerance):
                reason = 'level2_advanced'
                z = candidate
                advanced = True
                if trial_loss < best_level2_loss:
                    best_level2_loss = trial_loss
                    best_level2_z = candidate.copy()
                    level2_improved = True
                    best_level2_status = last_status
                    best_level2_alpha = alpha
            trial_record = dict(
                alpha=alpha, reason=reason,
                task_after=task_snapshot(trial),
                imitation_tip_error_m=float(imitation.tip_error_m),
                imitation_pose_error_deg=float(imitation.pose_error_deg),
                imitation_tip_budget_ok=tip_ok,
                imitation_pose_budget_ok=pose_ok,
                aperture_error_m=float(trial.aperture_error_m),
                opposition_axis_loss=trial_loss)
            if detailed_logging:
                trial_record['state_after'] = state_snapshot(candidate)
            record['trials'].append(trial_record)
            if advanced:
                break
            alpha *= config.backtracking_factor
        if not advanced:
            break

    final_z = best_level2_z if level2_improved else best_level1_z
    final_level = 2 if level2_improved else 1
    final_status = (best_level2_status if level2_improved
                    else best_level1_status)
    final_alpha = (best_level2_alpha if level2_improved
                   else best_level1_alpha)
    final_task = evaluate_trial_task(final_z)
    result = make_result(True, final_z, 'accepted', final_level,
                         records, final_status, final_alpha)
    diagnostics = dict(result.diagnostics)
    diagnostics.update(
        level1_base_aperture_error_m=float(base.aperture_error_m),
        level1_best_aperture_error_m=best_aperture,
        level2_aperture_allowance_m=config.level2_aperture_allowance_m,
        level2_opposition_axis_loss_before=float(
            np.square(level1_task.residual[level2_rows]).sum()),
        level2_opposition_axis_loss_after=float(
            np.square(final_task.residual[level2_rows]).sum()),
        level2_aperture_degradation_m=float(
            final_task.aperture_error_m-best_aperture))
    return RecoveryResult(
        accepted=result.accepted, z_final=result.z_final,
        delta_recovery=result.delta_recovery, alpha=result.alpha,
        reason=result.reason, qp_feasible=result.qp_feasible,
        qp_status=result.qp_status, diagnostics=diagnostics)
