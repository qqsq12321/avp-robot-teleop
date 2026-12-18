"""URDF hand morphology, semantic targets and initialization."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class LandmarkSpec:
    semantic: str
    link: str
    target: str
    weight: float
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class MorphologyProfile:
    name: str
    finger_order: tuple[str, ...]
    root_link: str
    mcp_links: dict[str, str]
    segment_lengths: dict[str, tuple[float, float, float]]
    pose_segments: tuple[tuple[str, str], ...]
    landmarks: tuple[LandmarkSpec, ...]
    actuation: dict[str, Any]
    initializer: dict[str, Any]
    thumb: dict[str, Any]
    active_joint_order: tuple[str, ...]
    velocity_limits_rad_s: tuple[float, ...]
    acceleration_limits_rad_s2: tuple[float, ...]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "MorphologyProfile":
        with Path(path).open("r", encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MorphologyProfile":
        if not isinstance(data, dict):
            raise ValueError("morphology profile must be a mapping")
        name = str(data.get("name", "")).strip()
        fingers = tuple(data.get("finger_order", ()))
        palm = data.get("palm", {})
        mcp_links = dict(palm.get("mcp_links", {}))
        segments = data.get("segments_m", {})
        if not name or not 2 <= len(fingers) <= 5 or len(set(fingers)) != len(fingers):
            raise ValueError("profile requires a name and two to five distinct fingers")
        if fingers[0] != "thumb" or any(finger not in FINGER_NAMES for finger in fingers):
            raise ValueError("finger_order must begin with thumb and use AVP finger names")
        if set(mcp_links) != set(fingers):
            raise ValueError("palm.mcp_links must contain every finger exactly once")
        segment_lengths = {}
        for finger in fingers if segments else ():
            values = tuple(float(value) for value in segments.get(finger, ()))
            if len(values) != 3 or any(value <= 0.0 for value in values):
                raise ValueError(f"segments_m.{finger} must contain three positive lengths")
            segment_lengths[finger] = values
        raw_pose_segments = data.get("pose_segments", (("mcp", "tip"),))
        pose_segments = tuple(tuple(str(point) for point in segment) for segment in raw_pose_segments)
        valid_targets = {"mcp", "pip", "dip", "tip"}
        if (not pose_segments or any(len(segment) != 2 for segment in pose_segments)
                or any(start not in valid_targets or end not in valid_targets or start == end
                       for start, end in pose_segments)):
            raise ValueError("pose_segments must contain distinct landmark-target pairs")

        landmarks = tuple(
            LandmarkSpec(
                semantic=str(item["semantic"]),
                link=str(item["link"]),
                target=str(item.get("target", str(item["semantic"]).rsplit("_", 1)[-1])),
                weight=float(item.get("weight", 1.0)),
                offset_m=tuple(float(v) for v in item.get("offset_m", (0.0, 0.0, 0.0))),
            )
            for item in data.get("landmarks", ())
        )
        semantics = [item.semantic for item in landmarks]
        if len(semantics) != len(set(semantics)):
            raise ValueError("duplicate semantic landmark")
        if any(len(item.offset_m) != 3 for item in landmarks):
            raise ValueError("landmark offset_m must have three values")
        if any(item.target not in {"mcp", "pip", "dip", "tip"} for item in landmarks):
            raise ValueError("landmark target must be mcp, pip, dip, or tip")
        if any(item.weight < 0.0 for item in landmarks):
            raise ValueError("landmark weight must be nonnegative")
        physical_keys = [(item.link, item.offset_m) for item in landmarks]
        if len(physical_keys) != len(set(physical_keys)):
            raise ValueError("duplicate physical landmark")
        motion_limits = data.get("motion_limits")
        if motion_limits is None:
            motion_limits = {}
            limits_required = False
        else:
            limits_required = True
        active_joint_order = tuple(str(v) for v in motion_limits.get("active_joint_order", ()))
        velocity_limits = tuple(float(v) for v in motion_limits.get("velocity_rad_s", ()))
        acceleration_limits = tuple(float(v) for v in motion_limits.get("acceleration_rad_s2", ()))
        if limits_required and (
            not active_joint_order
            or len(active_joint_order) != len(velocity_limits)
            or len(active_joint_order) != len(acceleration_limits)
        ):
            raise ValueError("motion limits require equal non-empty joint, velocity, and acceleration arrays")
        if limits_required and len(active_joint_order) != len(set(active_joint_order)):
            raise ValueError("motion limits active_joint_order must be unique")
        values = np.asarray(velocity_limits + acceleration_limits, dtype=np.float64)
        if limits_required and (not np.isfinite(values).all() or np.any(values <= 0.0)):
            raise ValueError("motion limits must be finite and positive")

        actuation = dict(data.get("actuation", {}))
        if actuation.get("type") not in {"identity", "urdf_mimic"}:
            raise ValueError("actuation.type must be identity or urdf_mimic")
        return cls(
            name=name,
            finger_order=fingers,
            root_link=str(palm.get("root_link", "")),
            mcp_links=mcp_links,
            segment_lengths=segment_lengths,
            pose_segments=pose_segments,
            landmarks=landmarks,
            actuation=actuation,
            initializer=dict(data.get("initializer", {})),
            thumb=dict(data.get("thumb", {})),
            active_joint_order=active_joint_order,
            velocity_limits_rad_s=velocity_limits,
            acceleration_limits_rad_s2=acceleration_limits,
        )


FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")

MCP_INDICES = np.array([1, 5, 9, 13, 17], dtype=np.int64)


PIP_INDICES = np.array([2, 6, 10, 14, 18], dtype=np.int64)


DIP_INDICES = np.array([3, 7, 11, 15, 19], dtype=np.int64)


TIP_INDICES = np.array([4, 8, 12, 16, 20], dtype=np.int64)


@dataclass(frozen=True)
class SemanticTargets:
    palm_frame: np.ndarray
    mcp: np.ndarray
    pip: np.ndarray
    dip: np.ndarray
    tip: np.ndarray
    segment_directions: np.ndarray
    pinch_distances: np.ndarray
    pinch_axes: np.ndarray


def _unit(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm > 1e-10:
        return vector / norm
    if fallback is not None:
        return np.asarray(fallback, dtype=np.float64).copy()
    return np.array([0.0, 1.0, 0.0], dtype=np.float64)


def build_palm_frame(
    keypoints: np.ndarray,
    hand_side: str,
    fallback: np.ndarray | None = None,
) -> np.ndarray:
    """Return columns `[x, y, z]` with +Y from wrist to four-MCP centroid."""
    points = np.asarray(keypoints, dtype=np.float64)
    if points.shape != (21, 3):
        raise ValueError(f"expected keypoints shape (21, 3), got {points.shape}")
    if hand_side not in {"left", "right"}:
        raise ValueError("hand_side must be left or right")
    centroid = points[[5, 9, 13, 17]].mean(axis=0)
    x_raw = points[5] - points[17]
    y_raw = centroid - points[0]
    if np.linalg.norm(x_raw) <= 1e-10 or np.linalg.norm(y_raw) <= 1e-10:
        if fallback is None:
            return np.eye(3, dtype=np.float64)
        fallback = np.asarray(fallback, dtype=np.float64)
        if fallback.shape != (3, 3) or not np.isfinite(fallback).all():
            raise ValueError("fallback palm frame must be a finite 3x3 matrix")
        return fallback.copy()
    x_axis = _unit(x_raw)
    y_orthogonal = y_raw - float(y_raw @ x_axis) * x_axis
    if np.linalg.norm(y_orthogonal) <= 1e-10:
        return np.eye(3, dtype=np.float64) if fallback is None else np.asarray(fallback).copy()
    y_axis = _unit(y_orthogonal)
    z_axis = _unit(np.cross(x_axis, y_axis))
    y_axis = _unit(np.cross(z_axis, x_axis))
    return np.column_stack([x_axis, y_axis, z_axis])


def build_semantic_targets(
    keypoints: np.ndarray,
    robot_mcp_anchors: np.ndarray,
    segment_lengths: np.ndarray,
    hand_side: str,
    robot_palm_frame: np.ndarray | None = None,
    fallback_frame: np.ndarray | None = None,
    finger_indices=(0, 1, 2, 3, 4),
) -> SemanticTargets:
    points = np.asarray(keypoints, dtype=np.float64)
    anchors = np.asarray(robot_mcp_anchors, dtype=np.float64)
    lengths = np.asarray(segment_lengths, dtype=np.float64)
    count = len(finger_indices)
    if anchors.shape != (count, 3) or lengths.shape != (count, 3):
        raise ValueError("robot geometry must match the mapped fingers")
    mcp_ids, pip_ids, dip_ids, tip_ids = (indices[list(finger_indices)]
                                       for indices in (MCP_INDICES, PIP_INDICES, DIP_INDICES, TIP_INDICES))
    human_frame = build_palm_frame(points, hand_side, fallback=fallback_frame)
    robot_frame = np.eye(3) if robot_palm_frame is None else np.asarray(robot_palm_frame, dtype=np.float64)
    rotation = robot_frame @ human_frame.T
    segments = np.stack(
        [
            points[pip_ids] - points[mcp_ids],
            points[dip_ids] - points[pip_ids],
            points[tip_ids] - points[dip_ids],
        ],
        axis=1,
    )
    directions = np.empty_like(segments)
    for finger in range(count):
        previous = robot_frame[:, 1]
        for segment in range(3):
            source = segments[finger, segment]
            if segment == 1 and lengths[finger, 0] <= 1e-10:
                source = points[dip_ids[finger]] - points[mcp_ids[finger]]
            if segment == 2 and lengths[finger, :2].sum() <= 1e-10:
                source = points[tip_ids[finger]] - points[mcp_ids[finger]]
            previous = _unit(rotation @ source, fallback=previous)
            directions[finger, segment] = previous
    mcp = anchors.copy()
    pip = mcp + lengths[:, 0, None] * directions[:, 0]
    dip = pip + lengths[:, 1, None] * directions[:, 1]
    tip = dip + lengths[:, 2, None] * directions[:, 2]
    human_pinch_vectors = points[tip_ids[1:]] - points[tip_ids[0]]
    pinch_distances = np.linalg.norm(human_pinch_vectors, axis=1)
    pinch_axes = np.empty_like(human_pinch_vectors)
    for index, vector in enumerate(human_pinch_vectors):
        pinch_axes[index] = _unit(rotation @ vector, fallback=robot_frame[:, 0])
    return SemanticTargets(
        human_frame, mcp, pip, dip, tip, directions, pinch_distances, pinch_axes
    )


class SemanticInitializer:
    def __init__(self, active_joint_names, config, lower, upper):
        self.active_joint_names = tuple(active_joint_names)
        self.config = dict(config or {})
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        if self.lower.shape != (len(self.active_joint_names),) or self.upper.shape != self.lower.shape:
            raise ValueError("initializer bounds must match active_joint_names")

    @staticmethod
    def _angle(a, b):
        a_norm, b_norm = np.linalg.norm(a), np.linalg.norm(b)
        if a_norm < 1e-10 or b_norm < 1e-10:
            return 0.0
        return float(np.arccos(np.clip((a @ b) / (a_norm * b_norm), -1.0, 1.0)))

    def extract_features(self, keypoints, hand_side):
        points = np.asarray(keypoints, dtype=np.float64)
        frame = build_palm_frame(points, hand_side)
        local = (points - points[0]) @ frame
        names = ("thumb", "index", "middle", "ring", "pinky")
        features = {}
        for index, name in enumerate(names):
            proximal = local[PIP_INDICES[index]] - local[MCP_INDICES[index]]
            middle = local[DIP_INDICES[index]] - local[PIP_INDICES[index]]
            distal = local[TIP_INDICES[index]] - local[DIP_INDICES[index]]
            features[f"{name}_flexion"] = self._angle(proximal, middle) + self._angle(middle, distal)
        thumb = local[TIP_INDICES[0]]
        signed_lateral = -thumb[0] if hand_side == "right" else thumb[0]
        features["thumb_opposition"] = float(np.arctan2(signed_lateral, max(abs(thumb[1]), 1e-10)))
        features["thumb_abduction"] = float(np.arctan2(thumb[2], max(np.linalg.norm(thumb[:2]), 1e-10)))
        return features

    def initialize(self, keypoints, previous_z, neutral_z, hand_side):
        neutral = np.asarray(neutral_z, dtype=np.float64)
        base = neutral.copy() if previous_z is None else np.asarray(previous_z, dtype=np.float64).copy()
        semantic = base.copy()
        features = self.extract_features(keypoints, hand_side)
        rules = self.config.get("joint_features", {})
        for slot, joint_name in enumerate(self.active_joint_names):
            rule = rules.get(joint_name)
            if rule is None:
                continue
            feature = str(rule["feature"])
            semantic[slot] = float(rule.get("scale", 1.0)) * features[feature] + float(rule.get("bias", 0.0))
        beta = float(self.config.get("beta", 0.7))
        result = beta * base + (1.0 - beta) * semantic
        return np.clip(result, self.lower, self.upper)


@dataclass(frozen=True)
class SemanticState:
    value: np.ndarray
    jacobian: np.ndarray
    scales: np.ndarray
    names: tuple[str, ...]


def _unit_with_jacobian(vector, jacobian, fallback=None):
    vector = np.asarray(vector, dtype=np.float64)
    jacobian = np.asarray(jacobian, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-10:
        unit = np.array([1.0, 0.0, 0.0]) if fallback is None else np.asarray(fallback, dtype=np.float64)
        return unit.copy(), np.zeros_like(jacobian), False
    unit = vector / norm
    derivative = (np.eye(3) - np.outer(unit, unit)) @ jacobian / norm
    return unit, derivative, True


def human_functional_candidates(keypoints, palm_frame):
    points = np.asarray(keypoints, dtype=np.float64)
    frame = np.asarray(palm_frame, dtype=np.float64)
    if points.shape != (21, 3) or frame.shape != (3, 3):
        raise ValueError("expected 21x3 keypoints and 3x3 palm frame")
    vectors_world = points[TIP_INDICES[1:]] - points[TIP_INDICES[0]]
    distances = np.linalg.norm(vectors_world, axis=1)
    vectors = vectors_world @ frame
    axes = np.stack([_unit_with_jacobian(v, np.zeros((3, 0)))[0] for v in vectors])
    return distances, axes


def robot_pose_segment_semantics(segment_starts, segment_ends,
                                 j_segment_starts, j_segment_ends,
                                 direction_scale):
    """Return normalized directions for profile-defined finger segments.

    Inputs are shaped ``(fingers, segments_per_finger, 3)``.  The
    profile may use two segments for a coupled hand and three for a fully
    articulated hand; each segment contributes exactly three tangent-space
    direction coordinates.
    """
    if direction_scale <= 0.0:
        raise ValueError("direction scale must be positive")
    starts = np.asarray(segment_starts, dtype=np.float64)
    ends = np.asarray(segment_ends, dtype=np.float64)
    j_starts = np.asarray(j_segment_starts, dtype=np.float64)
    j_ends = np.asarray(j_segment_ends, dtype=np.float64)
    if (starts.ndim != 3 or not 2 <= starts.shape[0] <= 5 or starts.shape[-1] != 3
            or ends.shape != starts.shape or j_starts.shape[:3] != starts.shape
            or j_ends.shape != j_starts.shape):
        raise ValueError("expected matching (fingers, segments, 3) points and Jacobians")
    values, jacobians, names = [], [], []
    for finger in range(starts.shape[0]):
        for segment in range(starts.shape[1]):
            value, jacobian, _ = _unit_with_jacobian(
                ends[finger, segment] - starts[finger, segment],
                j_ends[finger, segment] - j_starts[finger, segment],
            )
            values.append(value)
            jacobians.append(jacobian)
            names.extend(f"finger_{finger}_segment_{segment}_{axis}" for axis in "xyz")
    count = len(values) * 3
    return SemanticState(
        np.concatenate(values), np.vstack(jacobians),
        np.full(count, direction_scale), tuple(names),
    )



def map_urdf_fingers(robot):
    """Build a profile from explicitly named URDF points in robot.fingers."""
    fingers = robot.get('fingers')
    if not isinstance(fingers, dict) or not 2 <= len(fingers) <= 5 or 'thumb' not in fingers:
        raise ValueError('robot.fingers must map thumb and one to four other fingers')
    order = tuple(name for name in FINGER_NAMES if name in fingers)
    if len(order) != len(fingers) or not robot.get('origin_link') or not robot.get('urdf_path'):
        raise ValueError('URDF mapping requires AVP finger names, origin_link and urdf_path')
    for finger, points in fingers.items():
        if (not isinstance(points, dict) or not {'mcp', 'tip'} <= points.keys()
                or not points.keys() <= {'mcp', 'pip', 'dip', 'tip'}
                or any(not isinstance(link, str) or not link for link in points.values())):
            raise ValueError(f'{finger} requires URDF mcp and tip links, with optional pip and dip')
    targets = [point for point in ('mcp', 'pip', 'dip', 'tip')
               if all(point in fingers[finger] for finger in order)]
    profile = MorphologyProfile.from_dict({
        'name': robot.get('type', 'urdf_hand'),
        'finger_order': order,
        'palm': {'root_link': robot['origin_link'],
                 'mcp_links': {name: fingers[name]['mcp'] for name in order}},
        'pose_segments': list(zip(targets, targets[1:])),
        'landmarks': [
            {'semantic': f'{finger}_{point}', 'link': fingers[finger][point],
             'target': point, 'weight': float(point == 'tip')}
            for finger in order for point in targets
        ],
        'actuation': {'type': 'urdf_mimic'},
    })
    mapped = {
        **robot, 'num_fingers': len(order),
        'tip_links': [fingers[name]['tip'] for name in order],
        'link1_names': [fingers[name]['mcp'] for name in order],
        'link3_names': [fingers[name].get('pip', fingers[name]['mcp']) for name in order],
        'link4_names': [fingers[name].get('dip', fingers[name].get('pip', fingers[name]['mcp']))
                        for name in order],
    }
    return mapped, profile
