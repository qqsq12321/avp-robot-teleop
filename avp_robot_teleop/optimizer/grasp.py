"""Pinch intent, grasp geometry and temporal recovery state."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class FunctionalIntent:
    active: bool
    finger_index: int
    distance_m: float
    axis: np.ndarray
    confidence: float


class PinchIntentTracker:
    def __init__(self, enter_m: float, exit_m: float, switch_margin_m: float,
                 minimum_active_frames: int, pair_count: int = 4):
        if not (0.0 < enter_m < exit_m):
            raise ValueError("pinch thresholds require 0 < enter < exit")
        if switch_margin_m < 0.0 or minimum_active_frames < 1:
            raise ValueError("switch margin and dwell time must be nonnegative")
        self.enter_m = float(enter_m)
        self.exit_m = float(exit_m)
        self.switch_margin_m = float(switch_margin_m)
        self.minimum_active_frames = int(minimum_active_frames)
        if not 1 <= pair_count <= 4:
            raise ValueError('pinch tracker requires one to four pairs')
        self.pair_count = pair_count
        self.reset()

    def reset(self) -> None:
        self._active = -1
        self._candidate = -1
        self._candidate_frames = 0
        self._last_axes = np.tile([1.0, 0.0, 0.0], (self.pair_count, 1))

    def update(self, distances_m: np.ndarray, axes: np.ndarray) -> FunctionalIntent:
        distances = np.asarray(distances_m, dtype=np.float64)
        axes = np.asarray(axes, dtype=np.float64)
        if distances.shape != (self.pair_count,) or axes.shape != (self.pair_count, 3):
            raise ValueError("pinch distances and axes must match the mapped pairs")
        if not np.isfinite(distances).all() or not np.isfinite(axes).all():
            raise ValueError("pinch inputs must be finite")

        axis_valid = np.linalg.norm(axes, axis=1) > 1e-10
        normalized = self._last_axes.copy()
        normalized[axis_valid] = axes[axis_valid] / np.linalg.norm(
            axes[axis_valid], axis=1, keepdims=True
        )
        self._last_axes[axis_valid] = normalized[axis_valid]

        closest = int(np.argmin(distances))
        if self._active >= 0 and distances[self._active] >= self.exit_m:
            self._active = -1
            self._candidate = -1
            self._candidate_frames = 0

        target = closest
        eligible = distances[target] < self.enter_m
        if self._active >= 0 and target != self._active:
            eligible = eligible and (
                distances[target] + self.switch_margin_m < distances[self._active]
            )
        if self._active < 0 or target != self._active:
            if eligible:
                if target == self._candidate:
                    self._candidate_frames += 1
                else:
                    self._candidate = target
                    self._candidate_frames = 1
                if self._candidate_frames >= self.minimum_active_frames:
                    self._active = target
                    self._candidate = -1
                    self._candidate_frames = 0
            elif self._active < 0:
                self._candidate = -1
                self._candidate_frames = 0

        if self._active < 0:
            return FunctionalIntent(False, -1, float(distances[closest]), normalized[closest], 0.0)
        finger = self._active
        confidence = 1.0 if axis_valid[finger] else 0.25
        return FunctionalIntent(
            True, finger, float(distances[finger]), normalized[finger].copy(), confidence
        )


@dataclass(frozen=True)
class SphereGraspSpec:
    center_m: np.ndarray
    radius_m: float
    frame: str='robot_root'
    def __post_init__(self):
        c=np.array(self.center_m,float,copy=True)
        if c.shape!=(3,) or not np.isfinite(c).all() or not np.isfinite(self.radius_m) or self.radius_m<=0 or self.frame!='robot_root':
            raise ValueError('sphere grasp object requires finite center[3], positive radius and robot_root frame')
        c.setflags(write=False);object.__setattr__(self,'center_m',c)


@dataclass(frozen=True)
class GraspFrameConfig:
    center_tolerance_m: float=.01;aperture_tolerance_m: float=.005
    opposition_kappa: float=.5;axis_tolerance_deg: float=15.
    center_scale_m: float=.01;aperture_scale_m: float=.005
    opposition_scale: float=.5;axis_scale_rad: float=np.deg2rad(15.)
    center_weight: float=1.;aperture_weight: float=1.;opposition_weight: float=1.;axis_weight: float=1.
    def __post_init__(self):
        v=np.array([getattr(self,f.name) for f in fields(self)],float)
        if not np.isfinite(v).all() or np.any(v<0) or min(self.center_scale_m,self.aperture_scale_m,self.opposition_scale,self.axis_scale_rad)<=0 or self.opposition_kappa>1 or self.axis_tolerance_deg>180:
            raise ValueError('invalid grasp-frame settings')


@dataclass(frozen=True)
class GraspFrameEvaluation:
    valid: bool;reason: str;center_error_m: float;aperture_error_m: float
    axis_error_deg: float;opposition: float;raw_failure: bool;degradation: float
    residual: np.ndarray;jacobian: np.ndarray
    hard_satisfied: tuple|None=None
    minimum_radial_gap_m: float=float('nan')
    radial_gaps_m: np.ndarray|None=None
    radial_gap_jacobian: np.ndarray|None=None
    opposition_jacobian: np.ndarray|None=None
    opposition_limit: float=-.5
    aperture_limit_m: float=.005
    signed_aperture_error_m: float|None=None
    aperture_jacobian: np.ndarray|None=None
    center_jacobian: np.ndarray|None=None
    center_limit_m: float=.01
    axis_error_rad: float|None=None
    axis_jacobian: np.ndarray|None=None
    axis_limit_rad: float=np.deg2rad(15.)
    loss_order: tuple=('center','aperture','opposition','axis')


def _hinge(value,tolerance,scale,gradient,weight):
    if value<=tolerance:return 0.,np.zeros_like(gradient)
    return np.sqrt(weight)*(value-tolerance)/scale,np.sqrt(weight)*gradient/scale


def evaluate_grasp_frame(points,jacobians,spec,desired_axis,config):
    p,j=np.asarray(points,float),np.asarray(jacobians,float);ad=np.asarray(desired_axis,float)
    if p.shape!=(2,3) or j.ndim!=3 or j.shape[:2]!=(2,3) or ad.shape!=(3,) or not np.isfinite(np.r_[p.ravel(),j.ravel(),ad]).all():
        raise ValueError('invalid grasp-frame points, Jacobians or axis')
    nvars=j.shape[2];an=np.linalg.norm(ad)
    if an<1e-9:return GraspFrameEvaluation(False,'degenerate_desired_axis',*(float('nan'),)*4,True,float('nan'),np.full(4,np.nan),np.full((4,nvars),np.nan))
    ad=ad/an;v=p[1]-p[0];d=np.linalg.norm(v);rad=p-spec.center_m;rl=np.linalg.norm(rad,axis=1)
    if d<1e-9 or np.any(rl<1e-9):
        return GraspFrameEvaluation(False,'degenerate_geometry',*(float('nan'),)*4,True,float('nan'),np.full(4,np.nan),np.full((4,nvars),np.nan))
    axis=v/d;jv=j[1]-j[0];jd=axis@jv;ja=(np.eye(3)-np.outer(axis,axis))@jv/d
    midpoint=p.mean(axis=0);emv=midpoint-spec.center_m;em=np.linalg.norm(emv);jm=.5*(j[0]+j[1])
    gem=np.zeros(nvars) if em<1e-12 else emv/em@jm
    signed_ap=d-2*spec.radius_m;ea=abs(signed_ap);gea=np.sign(signed_ap)*jd
    normals=rad/rl[:,None]
    jn=[(np.eye(3)-np.outer(normals[k],normals[k]))@j[k]/rl[k] for k in range(2)]
    side=float(np.clip(normals[0]@normals[1],-1,1));jside=normals[1]@jn[0]+normals[0]@jn[1]
    dot=float(np.clip(axis@ad,-1,1));angle=np.arccos(dot);den=np.sqrt(max(1-dot*dot,1e-12));jangle=-(ad@ja)/den
    rows=[];grads=[]
    for args in [(em,config.center_tolerance_m,config.center_scale_m,gem,config.center_weight),
                 (ea,config.aperture_tolerance_m,config.aperture_scale_m,gea,config.aperture_weight),
                 (side+config.opposition_kappa,0.,config.opposition_scale,jside,config.opposition_weight),
                 (angle,np.deg2rad(config.axis_tolerance_deg),config.axis_scale_rad,jangle,config.axis_weight)]:
        r,g=_hinge(*args);rows.append(r);grads.append(g)
    residual=np.asarray(rows);jac=np.asarray(grads)
    # Center error is measured/optimized but does not trigger compensation.
    failure=bool(ea>config.aperture_tolerance_m or side>-config.opposition_kappa)
    # Center remains a soft objective, not a preserved hard condition.
    hard=(True,ea<=config.aperture_tolerance_m,
          side<=-config.opposition_kappa)
    radial_gaps=rl-spec.radius_m
    radial_jac=np.asarray([normals[k]@j[k] for k in range(2)])
    radial_gap=float(np.min(radial_gaps))
    return GraspFrameEvaluation(True,'valid',float(em),float(ea),float(np.degrees(angle)),side,
        failure,float(residual@residual),residual,jac,hard,radial_gap,radial_gaps,radial_jac,
        jside,-config.opposition_kappa,config.aperture_tolerance_m,
        signed_aperture_error_m=float(signed_ap), aperture_jacobian=jd,
        center_jacobian=gem, center_limit_m=config.center_tolerance_m,
        axis_error_rad=float(angle), axis_jacobian=jangle,
        axis_limit_rad=np.deg2rad(config.axis_tolerance_deg))


def evaluate_grasp_frame_points(points, spec, desired_axis, config):
    """Evaluate exact grasp geometry without computing joint derivatives."""
    points = np.asarray(points, dtype=float)
    if points.shape != (2, 3):
        raise ValueError('grasp-frame points must have shape (2, 3)')
    return evaluate_grasp_frame(
        points, np.zeros((2, 3, 0), dtype=float), spec, desired_axis,
        config)


@dataclass(frozen=True)
class LiveSphereState:
    spec: SphereGraspSpec
    axis: np.ndarray
    finger_index: int

    def __post_init__(self):
        axis=np.array(self.axis,float,copy=True)
        if axis.shape!=(3,) or not np.isfinite(axis).all() or np.linalg.norm(axis)<1e-9:
            raise ValueError('live sphere requires a finite nondegenerate axis')
        axis/=np.linalg.norm(axis);axis.setflags(write=False)
        object.__setattr__(self,'axis',axis)


def update_live_sphere(previous,active,finger_index,target_pair,axis,
                       minimum_thickness_m=.001,maximum_thickness_m=.1,
                       thickness_m=None,center_m=None):
    if not active:
        return None
    points=np.asarray(target_pair,float);direction=np.asarray(axis,float)
    if points.shape!=(2,3) or direction.shape!=(3,) or not np.isfinite(np.r_[points.ravel(),direction]).all():
        raise ValueError('invalid live virtual object target')
    distance=float(np.linalg.norm(points[1]-points[0]) if thickness_m is None else thickness_m)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError('live virtual object thickness must be finite and nonnegative')
    axis_norm=float(np.linalg.norm(direction))
    if axis_norm<1e-9:
        raise ValueError('live virtual object thickness or axis is invalid')
    if distance>maximum_thickness_m:
        raise ValueError('live virtual object thickness or axis is invalid')
    radius=.5*max(distance,minimum_thickness_m)
    center = points.mean(axis=0) if center_m is None else np.asarray(
        center_m, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError('live virtual object center must be finite center[3]')
    spec=SphereGraspSpec(center,radius,'robot_root')
    return LiveSphereState(spec,direction/axis_norm,int(finger_index))


@dataclass
class FailureHysteresis:
    enter_frames: int=3
    exit_frames: int=3
    def __post_init__(self):
        if self.enter_frames<1 or self.exit_frames<1:raise ValueError('hysteresis frames must be positive')
        self.reset()
    def reset(self):
        self.active=False;self._fail=0;self._success=0
        self._previous_final_aperture_error=None
        self._aperture_decrease_streak=0
    def hold(self):return self.active
    def observe_base_against_previous_final(self,base_error,valid):
        """Compare this Base candidate with the previous committed output."""
        reference=self._previous_final_aperture_error
        if (not valid or not np.isfinite(base_error)
                or reference is None or not np.isfinite(reference)):
            self._aperture_decrease_streak=0
            return False,self._aperture_decrease_streak,reference
        better=float(base_error) < float(reference)-1e-9
        self._aperture_decrease_streak=(
            self._aperture_decrease_streak+1 if better else 0)
        return better,self._aperture_decrease_streak,float(reference)
    def record_final_aperture_error(self,error,valid):
        if not valid or not np.isfinite(error):
            self._previous_final_aperture_error=None
            self._aperture_decrease_streak=0
        else:
            self._previous_final_aperture_error=float(error)
    def clear_aperture_decrease_streak(self):
        self._aperture_decrease_streak=0
    def update(self,raw_failure):
        if raw_failure:
            self._fail+=1;self._success=0
            if self._fail>=self.enter_frames:self.active=True
        else:
            self._success+=1;self._fail=0
            if self._success>=self.exit_frames:self.active=False
        return self.active
