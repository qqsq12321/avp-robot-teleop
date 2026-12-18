"""AVP live and replay sources emitting the same normalized tracking frame."""
import copy
from dataclasses import dataclass, replace, field
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .cartesian import transform


VP_TO_MEDIAPIPE = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 24)


@dataclass(frozen=True)
class TrackingFrame:
    sequence: int
    received_at: float
    source_timestamp: float | None
    wrist_poses: dict
    landmarks: dict
    valid: dict
    invalid_details: dict = field(default_factory=dict)

    def fresh(self, now, timeout, side):
        return bool(self.valid.get(side, False) and 0 <= now - self.received_at <= timeout)


    def freshness_issue(self, now, timeout, side):
        if not self.valid.get(side, False):
            detail = self.invalid_details.get(side, 'hand pose or landmarks unavailable')
            return f'{side} hand tracking invalid: {detail}'
        age = now - self.received_at
        if not 0 <= age <= timeout:
            return f'AVP frame age {age * 1000:.0f} ms outside 0–{timeout * 1000:.0f} ms (seq {self.sequence})'
        return None


class AVPFrameAdapter:
    """Timestamp field and validity fields are configurable per streamer version.

    No timestamp: fingerprint packets. Identical stationary poses expire, rather
    than allowing a disconnected stream to move the robot indefinitely.
    """
    def __init__(self, timestamp_key=None, validity_keys=None, wrist_keys=None):
        self.timestamp_key = timestamp_key
        self.validity_keys = validity_keys or {}
        self.wrist_keys = wrist_keys or {s: f'{s}_wrist' for s in ('left', 'right')}
        self._token = None
        self._frame = None
        self._sequence = 0
        self._source_highwater = None

    def update(self, packet, now=None, *, packet_sequence=None):
        now = time.monotonic() if now is None else now
        wrists, points, valid, invalid_details = {}, {}, {}, {}
        for side in ('left', 'right'):
            try:
                wrists[side] = transform(packet[self.wrist_keys[side]])
                fingers = np.asarray(packet[f'{side}_fingers'], dtype=float).copy()
                if fingers.shape != (25, 4, 4) or not np.isfinite(fingers).all():
                    raise ValueError('Invalid finger transforms')
                points[side] = fingers[list(VP_TO_MEDIAPIPE), :3, 3].copy()
                key = self.validity_keys.get(side)
                if key and not packet.get(key, False):
                    raise ValueError(f'tracking flag {key} is false or missing')
                if np.linalg.norm(np.ptp(points[side], axis=0)) <= 1e-6:
                    raise ValueError('finger landmarks collapsed to one point')
                valid[side] = True
            except KeyError as exc:
                valid[side] = False
                invalid_details[side] = f'missing packet field {exc.args[0]}'
            except (ValueError, TypeError) as exc:
                valid[side] = False
                invalid_details[side] = str(exc)
        stamp = None
        if self.timestamp_key:
            try:
                stamp = float(packet[self.timestamp_key])
                if not np.isfinite(stamp):
                    raise ValueError('Non-finite source timestamp')
            except (KeyError, TypeError, ValueError):
                valid = {s: False for s in valid}
                invalid_details = {s: f'invalid source timestamp {self.timestamp_key}' for s in valid}
            if stamp is not None:
                if self._source_highwater is not None and stamp < self._source_highwater:
                    valid = {s: False for s in valid}
                    invalid_details = {s: 'source timestamp moved backwards' for s in valid}
                else:
                    self._source_highwater = stamp
            token = stamp
        elif packet_sequence is not None:
            token = packet_sequence
        else:
            digest = hashlib.sha256()
            for side in ('left', 'right'):
                digest.update(str(valid[side]).encode())
                for value in (wrists.get(side), points.get(side)):
                    if value is not None:
                        digest.update(value.tobytes())
            token = digest.digest()
        if self._frame is not None and token == self._token:
            # Validity loss must be acted on even if a source repeats its timestamp.
            return TrackingFrame(self._frame.sequence, self._frame.received_at, stamp,
                                 wrists, points, valid, invalid_details)
        self._sequence += 1
        self._token = token
        self._frame = TrackingFrame(self._sequence, now, stamp, wrists, points, valid, invalid_details)
        return self._frame


def convert_vp_to_mediapipe(fingers_mat: np.ndarray) -> np.ndarray:
    """Convert VisionPro (25, 4, 4) to MediaPipe (21, 3) format."""
    mediapipe_pose = np.zeros((21, 3), dtype=np.float32)
    for mp_idx, vp_idx in enumerate(VP_TO_MEDIAPIPE):
        mediapipe_pose[mp_idx] = fingers_mat[vp_idx][:3, 3]
    return mediapipe_pose


class VisionPro:
    def __init__(self, ip: str = "192.168.50.127", timestamp_key=None,
                 validity_keys=None, wrist_keys=None, streamer=None):
        self._sdk_replaces_packets = streamer is None
        self._last_packet = None
        self._packet_sequence = 0
        if streamer is None:
            from avp_stream import VisionProStreamer
            streamer = VisionProStreamer(ip=ip)
        self.streamer = streamer
        self._frame_adapter = AVPFrameAdapter(timestamp_key, validity_keys, wrist_keys)

    def get_fingers_data(self) -> dict:
        data = self.streamer.latest
        return {
            "left_fingers": convert_vp_to_mediapipe(data["left_fingers"]),
            "right_fingers": convert_vp_to_mediapipe(data["right_fingers"]),
        }

    def get_tracking_frame(self):
        """Snapshot wrist and fingers from the same latest AVP packet."""
        packet = self.streamer.latest
        sequence = None
        if self._sdk_replaces_packets:
            # VisionProStreamer replaces latest on each received update.
            # Retain the old object so Python cannot reuse its identity here.
            if packet is not self._last_packet:
                self._last_packet = packet
                self._packet_sequence += 1
            sequence = self._packet_sequence
        return self._frame_adapter.update(copy.deepcopy(packet or {}), packet_sequence=sequence)

    def close(self):
        close = getattr(self.streamer, "close", None)
        if close is not None:
            close()


# Tracking Streamer files store matrices in column-major order. The live SDK
# applies this basis change to world-space wrists, but not local finger joints.
_Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0],
                         [0, 1, 0, 0], [0, 0, 0, 1]])
_LANDMARKS = ('forearmWrist', 'thumbKnuckle', 'thumbIntermediateBase',
              'thumbIntermediateTip', 'thumbTip') + tuple(
    finger + joint
    for finger in ('index', 'middle', 'ring', 'little')
    for joint in ('Knuckle', 'IntermediateBase', 'IntermediateTip', 'Tip')
)


def _matrix(value):
    flat = np.asarray(value, dtype=float)
    if flat.shape != (16,) or not np.isfinite(flat).all():
        raise ValueError('expected a finite column-major 4x4 matrix')
    return flat.reshape(4, 4).T


def _native_frame(row, sequence, timestamp, received_at):
    wrists, points, valid, details = {}, {}, {}, {}
    for side in ('left', 'right'):
        try:
            hand = row.get(f'{side}Hand') or {}
            wrist = transform(_Y_UP_TO_Z_UP @ _matrix(hand['wrist']))
            # In this format forearmWrist is the local origin. Some frames
            # omit it while retaining the world wrist and all finger joints.
            local_origin = (_matrix(hand['forearmWrist'])[:3, 3]
                            if 'forearmWrist' in hand else np.zeros(3))
            landmarks = np.vstack([local_origin, *(
                _matrix(hand[joint])[:3, 3] for joint in _LANDMARKS[1:]
            )])
            if np.linalg.norm(np.ptp(landmarks, axis=0)) <= 1e-6:
                raise ValueError('finger landmarks collapsed to one point')
            wrists[side], points[side], valid[side] = wrist, landmarks, True
        except (KeyError, TypeError, ValueError) as exc:
            valid[side] = False
            details[side] = f'invalid recorded hand: {exc}'
    return TrackingFrame(sequence, received_at, timestamp, wrists, points, valid, details)


class VisionProReplay:
    def __init__(self, path):
        path = Path(path)
        self.path = path / 'tracking.jsonl' if path.is_dir() else path
        self.stream = self.path.open(encoding='utf-8')
        self.first_t = None
        self.start_t = None
        self.paused_at = None
        self.previous_t = None
        self.pending = self.last = None
        self.finished = False
        self.line_number = 0
        self.sequence = 0

    def _read_pending(self):
        for line in self.stream:
            self.line_number += 1
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                native = 't' not in row
                timestamp = float(row['timestamp' if native else 't'])
                if not np.isfinite(timestamp) or (
                    self.previous_t is not None and timestamp < self.previous_t
                ):
                    raise ValueError('timestamps must be finite and nondecreasing')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{self.path}:{self.line_number}: invalid replay frame: {exc}') from exc
            self.previous_t = timestamp
            self.pending = row, native, timestamp
            return
        self.finished = True

    def pause_clock(self, paused):
        now = time.monotonic()
        if paused:
            if self.paused_at is None:
                self.paused_at = now
        elif self.paused_at is not None:
            if self.start_t is not None:
                gap = now - self.paused_at
                self.start_t += gap
                if self.last is not None:
                    self.last = replace(self.last, received_at=self.last.received_at + gap)
            self.paused_at = None

    def get_tracking_frame(self):
        now = time.monotonic()
        if self.start_t is None:
            self.start_t = now
        # Consume all due frames and return only the newest, like live AVP.
        selected = None
        while not self.finished:
            if self.pending is None:
                self._read_pending()
                if self.finished:
                    break
            row, native, timestamp = self.pending
            if self.first_t is None:
                self.first_t = timestamp
            due = self.start_t + (timestamp - self.first_t)
            if now < due:
                break
            self.sequence += 1
            selected = row, native, timestamp, due, self.sequence
            self.pending = None
        if selected is not None:
            row, native, timestamp, due, sequence = selected
            if native:
                self.last = _native_frame(row, sequence, timestamp, due)
            else:
                points = {k: np.asarray(v, dtype=float) for k, v in row['landmarks'].items()}
                if any(p.shape != (21, 3) or not np.isfinite(p).all() for p in points.values()):
                    raise ValueError('Invalid replay landmarks')
                self.last = TrackingFrame(
                    int(row['sequence']), due, row.get('source_timestamp'),
                    {k: transform(v) for k, v in row['wrist_poses'].items()},
                    points, row['valid'], row.get('invalid_details', {}),
                )
        return self.last

    def close(self):
        self.stream.close()


def demo_frame(sequence, now):
    wrist = np.eye(4)
    wrist[0, 3] = .005 * np.sin(sequence / 20)
    p = np.zeros((21, 3))
    # Non-degenerate five-finger hand, also usable by existing five-finger optimizers.
    p[1:5] = [[-.02, .015, 0], [-.03, .03, 0], [-.035, .045, 0], [-.04, .06, 0]]
    for start, x in [(5, -.02), (9, 0), (13, .02), (17, .035)]:
        for j in range(4):
            p[start + j] = [x, .04 + j * .02, 0]
    return TrackingFrame(sequence, now, None, {'right': wrist, 'left': wrist.copy()},
                         {'right': p, 'left': p.copy()}, {'right': True, 'left': True})


def serializable(frame):
    return {'t': frame.received_at, 'sequence': frame.sequence,
            'source_timestamp': frame.source_timestamp, 'valid': frame.valid,
            'wrist_poses': {k: v.tolist() for k, v in frame.wrist_poses.items()},
            'landmarks': {k: v.tolist() for k, v in frame.landmarks.items()}}
