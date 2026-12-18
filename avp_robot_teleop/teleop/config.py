"""Composition paths are relative to the file that declares them."""
from pathlib import Path
import numpy as np
import yaml
from .cartesian import transform
from ..hardware.piper_kinematics import PiperKinematics


def _read_mapping(path):
    with path.open(encoding='utf-8') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f'Expected a YAML mapping in {path}')
    return data


def _merge(defaults, overrides):
    result = dict(defaults)
    for key, value in overrides.items():
        previous = result.get(key)
        result[key] = _merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return result


def load_profile(path, *, ik=None, real_side=None):
    path = Path(path).resolve()
    cfg = _read_mapping(path)
    real_sides = cfg.pop('real_sides', {})
    if real_side is not None:
        if (real_side not in ('left', 'right') or not isinstance(real_sides, dict)
                or not isinstance(real_sides.get(real_side), dict)):
            raise ValueError(f'Profile {path} has no built-in {real_side} hardware configuration')
        cfg = _merge(cfg, real_sides[real_side])
    arm_profile = cfg.pop('arm_profile', None)
    hand_profile = cfg.pop('hand_profile', None)
    if arm_profile is not None:
        arm_path = (path.parent / arm_profile).resolve()
        arm_defaults = _read_mapping(arm_path)
        simulation = arm_defaults.get('simulation', {})
        if 'model_path' in simulation:
            simulation['model_path'] = str((arm_path.parent / simulation['model_path']).resolve())
        cfg = _merge(arm_defaults, cfg)

    hand_dir = path.parent
    if hand_profile is not None:
        hand_path = (path.parent / hand_profile).resolve()
        overrides = cfg.get('hand', {})
        defaults = _read_mapping(hand_path)
        if 'retarget_config' not in overrides:
            hand_dir = hand_path.parent
        else:
            defaults.pop('retarget_config', None)
        cfg['hand'] = _merge(defaults, overrides)
    for key in ('input', 'arm', 'hand', 'tool', 'runtime', 'transports'):
        if not isinstance(cfg.get(key), dict):
            raise ValueError(f'Missing configuration section: {key}')
    if cfg['input'].get('type') not in ('visionpro', 'visionpro_replay') or cfg['arm'].get('type') != 'piper':
        raise ValueError('This entry point supports Vision Pro and Piper')
    replay_path = cfg['input'].get('path')
    if replay_path is not None:
        if not isinstance(replay_path, str) or not replay_path.strip():
            raise ValueError('input.path must be a non-empty replay path')
        cfg['input']['path'] = str((path.parent / replay_path).resolve())
    if cfg['input'].get('hand_side') not in ('left', 'right'):
        raise ValueError('hand_side must be left/right')
    retarget = cfg['hand'].get('retarget_config')
    if isinstance(retarget, str):
        retarget_path = (hand_dir / retarget).resolve()
        if not retarget_path.is_file():
            raise ValueError('Hand retarget config does not exist')
        cfg['hand']['retarget_config'] = str(retarget_path)
    elif not isinstance(retarget, dict) or not retarget:
        raise ValueError('hand.retarget_config must be a mapping or a YAML path')
    cfg['hand']['retarget_base_dir'] = hand_dir
    cfg['tool']['flange_to_tcp'] = transform(cfg['tool']['flange_to_tcp'])
    axes = np.eye(4); axes[:3, :3] = np.asarray(cfg['arm']['mapping']['axes'], dtype=float)
    transform(axes)
    ik = ik or cfg['arm'].get('ik', 'diffik')
    if ik not in ('diffik', 'sdbrain'):
        raise ValueError('arm.ik must be diffik or sdbrain')
    cfg['arm']['ik'] = ik
    for key in ('control_hz', 'tracking_timeout_s'):
        value = float(cfg['runtime'][key])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    smoothing = cfg['arm'].get('smoothing', {})
    if ik == 'diffik':
        if not isinstance(smoothing, dict):
            raise ValueError('arm.smoothing must be a mapping')
        for key in ('position_tau_s', 'rotation_tau_s'):
            value = float(smoothing.get(key, .2))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and non-negative')
            smoothing[key] = value
        cfg['arm']['smoothing'] = smoothing
    startup = cfg['arm'].get('startup', {})
    if not isinstance(startup.get('home_on_start', False), bool):
        raise ValueError('home_on_start must be a boolean')
    if startup.get('home_on_start', False):
        goal = np.deg2rad(np.asarray(startup.get('safe_start_joints_deg'), dtype=float))
        if ik == 'sdbrain':
            from ..hardware.urdf_piper_kinematics import UrdfPiperKinematics
            k = UrdfPiperKinematics()
        else:
            k = PiperKinematics()
        if (goal.shape != (6,) or not np.isfinite(goal).all()
                or np.any(goal < k.joint_min) or np.any(goal > k.joint_max)):
            raise ValueError('Invalid startup joint posture')
        for key in ('timeout_s', 'tolerance_deg', 'feedback_wait_s'):
            value = float(startup.get(key, 1.))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'Startup {key} must be finite and positive')
    bus = cfg['arm']['transport']
    if bus not in cfg['transports'] or cfg['transports'][bus].get('type') != 'piper_sdk':
        raise ValueError('Piper requires a piper_sdk transport')
    if cfg['hand']['output'].get('type') == 'piper_gripper' and cfg['hand']['output'].get('transport') != bus:
        raise ValueError('Piper arm and native gripper must share one transport')
    if 'model_path' in cfg.get('simulation', {}):
        cfg['simulation']['model_path'] = str((path.parent / cfg['simulation']['model_path']).resolve())
    return cfg
