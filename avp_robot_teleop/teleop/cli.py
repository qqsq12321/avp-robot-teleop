"""AVP + Piper + configurable hand. Default configuration is hardware-free."""
from __future__ import annotations
import argparse
from ipaddress import IPv4Address
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import select
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / 'resources'

from avp_robot_teleop import Retargeter
from avp_robot_teleop.hardware.piper_backend import PiperBackend
from avp_robot_teleop.hardware.registry import create_hand_output
from avp_robot_teleop.teleop.config import load_profile
from .inputs import VisionPro, VisionProReplay, demo_frame, serializable
from .differential_ik import DifferentialIKController, FlangeTwistController
from .pipe_control import PipeControl


def motion_sample(controller, frame, sent, aligned):
    """Log a controller tick, including measured feedback after the step."""
    mapper = controller.mapper
    q_actual = controller.bus.get_joint_position()
    q_target = controller.last_q
    q_wire = getattr(controller.bus, 'last_arm_command_rad', None)
    q_error = None if q_target is None or q_actual is None else q_target - q_actual
    actual_flange = None if q_actual is None else (
        controller.bus.kinematics.forward_kinematics(q_actual)
    )
    actual_tcp = None if actual_flange is None else actual_flange @ mapper.tool
    side = controller.side
    wrist = frame.wrist_poses.get(side) if frame is not None else None
    valid = bool(frame is not None and frame.valid.get(side, False))
    reference = mapper.wrist0
    target = mapper.target_tcp(wrist) if valid and wrist is not None and reference is not None else None
    tcp0 = None if mapper.tcp0 is None else mapper.tcp0[:3, 3]
    wrist_delta = (wrist[:3, 3] - reference[:3, 3]
                   if valid and wrist is not None and reference is not None else None)
    flange0 = mapper.flange0
    flange_delta = (actual_flange[:3, 3] - flange0[:3, 3]
                    if actual_flange is not None and flange0 is not None else None)

    def rotation(pose):
        return None if pose is None else Rotation.from_matrix(pose[:3, :3])

    def rotation_delta_deg(pose, origin):
        if pose is None or origin is None:
            return None
        relative = pose[:3, :3] @ origin[:3, :3].T
        return Rotation.from_matrix(relative).as_rotvec(degrees=True)

    wrist_rotation = rotation(wrist)
    flange_rotation = rotation(actual_flange)
    wrist_rotation_delta = rotation_delta_deg(wrist, reference) if valid else None

    def as_list(value):
        return None if value is None else value.tolist()

    sample = {
        't': time.monotonic(),
        'frame_sequence': None if frame is None else frame.sequence,
        'frame_source_timestamp': None if frame is None else frame.source_timestamp,
        'frame_received_at': None if frame is None else frame.received_at,
        'tracking_valid': valid,
        'tracking_issue': controller._tracking_issue(frame, time.monotonic()),
        'state': controller.state,
        'reason': controller.reason,
        'aligned': aligned,
        'command_sent': sent,
        'wrist_xyz_m': as_list(None if wrist is None else wrist[:3, 3]),
        'wrist_delta_m': as_list(wrist_delta),
        'wrist_delta_m_in_base': as_list(None if wrist_delta is None else mapper.axes @ wrist_delta),
        'wrist_quat_xyzw': as_list(None if wrist_rotation is None else wrist_rotation.as_quat()),
        'wrist_delta_rotvec_deg_in_base': as_list(
            None if wrist_rotation_delta is None else mapper.axes @ wrist_rotation_delta),
        'position_scale': mapper.position_scale,
        'aligned_tcp_m': as_list(tcp0),
        'target_tcp_delta_m': as_list(None if target is None else target[:3, 3] - tcp0),
        'target_tcp_pose': as_list(target),
        'ik_target_tcp_pose': as_list(controller.last_ik_target_tcp),
        'last_follow_command_tcp_pose': as_list(controller.last_command_tcp),
        'actual_flange_xyz_m': as_list(None if actual_flange is None else actual_flange[:3, 3]),
        'actual_flange_delta_m': as_list(flange_delta),
        'actual_flange_quat_xyzw': as_list(None if flange_rotation is None else flange_rotation.as_quat()),
        'actual_flange_delta_rotvec_deg': as_list(rotation_delta_deg(actual_flange, flange0)),
        'actual_tcp_delta_m': as_list(None if actual_tcp is None or tcp0 is None else actual_tcp[:3, 3] - tcp0),
        'actual_tcp_pose': as_list(actual_tcp),
        'actual_joints_rad': as_list(q_actual),
        'target_joints_rad': as_list(q_target),
        'last_sent_joints_rad': as_list(q_wire),
        'joint_tracking_error_rad': as_list(q_error),
    }

    diagnostics = getattr(controller, 'motion_diagnostics', None)
    if diagnostics is not None:
        sample['flange_twist'] = diagnostics()
    return sample


def _retargeter(cfg):
    hand_config = cfg['hand']['retarget_config']
    side = cfg['input']['hand_side']
    if isinstance(hand_config, dict):
        return Retargeter.from_config(hand_config, side, base_dir=cfg['hand']['retarget_base_dir'])
    return Retargeter.from_yaml(hand_config, side)


def main(argv=None):
    controller_factory = DifferentialIKController
    parser = argparse.ArgumentParser(description=__doc__)
    profiles = ROOT / 'config/profiles'
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--profile', default='piper_gripper',
                         choices=('piper_gripper', 'piper_inspire'))
    profile.add_argument('--config', type=Path, help='Path to a custom arm/hand YAML')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Force no hardware access')
    mode.add_argument('--real', action='store_true', help='Enable hardware access with verified calibration')
    mode.add_argument('--mujoco', action='store_true', help='Run the same controller against MuJoCo physics')
    parser.add_argument('--arm-side', choices=('left', 'right'), help='Tracked side in single-arm mode')
    parser.add_argument('--dual', action='store_true', help='Teleoperate two Piper arms in MuJoCo or on hardware')
    left_profile = parser.add_mutually_exclusive_group()
    left_profile.add_argument('--left-config', type=Path, help='Left arm/hand YAML for --dual')
    left_profile.add_argument('--left-profile', choices=('piper_gripper', 'piper_inspire'),
                              help='Left arm/hand profile for --dual')
    parser.add_argument('--base-spacing-m', type=float, default=.60,
                        help='Lateral distance between Piper bases in dual MuJoCo')
    parser.add_argument('--headless', action='store_true', help='MuJoCo physics without a GUI (requires --mujoco)')
    parser.add_argument('--input', choices=('live', 'replay', 'demo'),
                        help='Input source (default: live for the built-in profiles)')
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--demo', action='store_true', help='Synthetic input; auto-align in dry-run/MuJoCo')
    source.add_argument('--replay', help='Vision Pro recording directory or tracking JSONL; dry-run/MuJoCo only')
    parser.add_argument('--control-pipe', action='store_true', help='Read s/p/q from stdin and emit AVP_EVENT JSON')
    parser.add_argument('--describe-config', action='store_true', help='Print resolved device settings without opening devices')
    parser.add_argument('--avp-ip', type=IPv4Address, help='Override the AVP IPv4 address for live input')
    parser.add_argument('--auto-start', action='store_true', help='Auto-align fresh replay input; dry-run/MuJoCo only')
    parser.add_argument('--record-motion', help='Write wrist input, aligned arm targets and measured feedback as JSONL')
    parser.add_argument('--record-hardware', type=Path, help='Write synchronized-source AVP hardware telemetry JSONL')
    parser.add_argument('--record-cameras', type=Path, help='Write MuJoCo scene/wrist MP4s to a new directory')
    parser.add_argument('--record', help='Write normalized tracking frames as JSONL')
    parser.add_argument('--max-frames', type=int, default=0, help='Exit after N controller cycles; 0 means unlimited')
    parser.add_argument('--ik', choices=('diffik', 'sdbrain'), help='Select the arm IK (default: profile or diffik)')
    parser.add_argument('--flange-twist', action='store_true',
                        help='Assign wrist twist to Piper joint 6')
    parser.add_argument('--wrist-twist-axis', choices=('x', 'y', 'z', '-x', '-y', '-z'),
                        help='Choose the wrist-local axis at alignment')
    args = parser.parse_args(argv)
    if args.wrist_twist_axis is not None and not args.flange_twist:
        parser.error('--wrist-twist-axis requires --flange-twist')
    if args.flange_twist:
        if args.ik == 'sdbrain':
            parser.error('--flange-twist is only supported by diffik')
        args.ik = 'diffik'
        controller_factory = partial(FlangeTwistController, wrist_twist_axis=args.wrist_twist_axis)
    if args.arm_side and args.dual:
        parser.error('--arm-side applies only to single-arm sessions')
    if args.dual and not (args.mujoco or args.real):
        parser.error('--dual requires --mujoco or --real')
    if args.left_config is not None and not args.dual:
        parser.error('--left-config requires --dual')
    if args.left_profile is not None and not args.dual:
        parser.error('--left-profile requires --dual')
    if args.headless and not args.mujoco:
        parser.error('--headless requires --mujoco')
    if args.record_hardware is not None and not args.real:
        parser.error('--record-hardware requires --real')
    if args.record_cameras is not None and not args.mujoco:
        parser.error('--record-cameras requires --mujoco')
    profile_path = (args.config or profiles / f'{args.profile}.yaml').resolve()
    builtin_side = ('right' if args.dual else args.arm_side) if args.real and args.config is None else None
    cfg = load_profile(profile_path, ik=args.ik, real_side=builtin_side)
    ik_name = cfg['arm']['ik']
    kinematics_factory = None
    if ik_name == 'sdbrain':
        from avp_robot_teleop.hardware.urdf_piper_kinematics import UrdfPiperKinematics
        from .sdbrain_ik import SdbrainIKController
        controller_factory = SdbrainIKController
        kinematics_factory = UrdfPiperKinematics
    shorthand = 'demo' if args.demo else 'replay' if args.replay is not None else None
    if args.input is not None and shorthand is not None and args.input != shorthand:
        parser.error('--input conflicts with --replay or --demo')
    configured_input = 'replay' if cfg['input']['type'] == 'visionpro_replay' else 'live'
    input_mode = args.input or shorthand or configured_input
    if args.avp_ip is not None:
        if input_mode != 'live':
            parser.error('--avp-ip requires live input')
        cfg['input']['ip'] = str(args.avp_ip)
    replay_path = args.replay or cfg['input'].get('path')
    if input_mode == 'replay' and not replay_path:
        parser.error('Replay input requires --replay PATH or input.path in the configuration')
    dry_run = not args.real  # real hardware always requires an explicit invocation
    if args.real and (input_mode != 'live' or args.auto_start):
        parser.error('--real requires live input and manual alignment')
    configured_side = cfg['input']['hand_side']
    if args.real and args.arm_side and args.arm_side != configured_side:
        parser.error(f'Single-arm hardware YAML input.hand_side={configured_side} must match '
                     f'--arm-side {args.arm_side}; select the matching YAML or use the built-in profile')
    right_side = 'right' if args.dual else (args.arm_side or configured_side)
    cfg['input']['hand_side'] = right_side
    configs = {right_side: cfg}
    if args.dual:
        left_default = args.profile if args.config is None else 'piper_gripper'
        left_builtin = args.real and args.left_config is None
        left = load_profile(args.left_config or profiles / f'{args.left_profile or left_default}.yaml',
                            ik=ik_name, real_side='left' if left_builtin else None)
        left['input']['hand_side'] = 'left'
        configs = {'left': left, **configs}

    output_types = {side: config['hand']['output']['type'] for side, config in configs.items()}
    if args.record_hardware and set(output_types.values()) - {'piper_gripper', 'inspire_serial'}:
        parser.error('--record-hardware supports Piper grippers and Inspire RH56DFX')
    bus_configs = {
        side: config['transports'][config['arm']['transport']].copy()
        for side, config in configs.items()
    }
    for bus_config in bus_configs.values():
        bus_config.pop('type')

    if args.real:
        for side, config in configs.items():
            if config['runtime'].get('calibration_verified') is not True:
                calibration_key = (f'real_sides.{side}.runtime.calibration_verified'
                                   if not args.dual and builtin_side else 'runtime.calibration_verified')
                parser.error(f'{side}: verify axes, TCP, limits and hold; set {calibration_key}=true')
            if output_types[side] == 'retarget_only':
                parser.error(f'{side}: URDF-mapped hands require a hardware output driver in real mode')
        if args.dual:
            channels = [bus_config.get('can_name') for bus_config in bus_configs.values()]
            if any(not isinstance(name, str) or not name.strip() or name != name.strip()
                   for name in channels) or len(set(channels)) != 2:
                parser.error('Dual hardware requires two distinct CAN interface names in the arm profiles')
            ports = []
            for side, config in configs.items():
                if output_types[side] == 'inspire_serial':
                    port = config['hand']['output'].get('device')
                    if not isinstance(port, str) or not Path(port).is_absolute():
                        parser.error(f'{side}: Inspire requires an explicit absolute serial device path')
                    ports.append(Path(port).resolve())
            if len(set(ports)) != len(ports):
                parser.error('Dual Inspire requires distinct serial devices')
    inspire_paths = {}
    if args.mujoco:
        if any(kind not in ('piper_gripper', 'inspire_serial') for kind in output_types.values()):
            parser.error('MuJoCo supports Piper grippers and Inspire hands')
        inspire_paths = {
            side: ROOT / f'assets/inspire_hand/inspire_hand_{side}_mujoco.xml'
            for side, kind in output_types.items() if kind == 'inspire_serial'
        }

    if args.describe_config:
        print(json.dumps({
            'devices': {side: {'can_name': bus_configs[side].get('can_name'),
                               'hand': output_types[side],
                               **({'serial_device': config['hand']['output'].get('device'),
                                   'hand_id': config['hand']['output'].get('hand_id')}
                                  if output_types[side] == 'inspire_serial' else {}),
                               'home_on_start': config['arm'].get('startup', {}).get('home_on_start', False)}
                        for side, config in configs.items()},
            'input': input_mode,
            'ik': ik_name,
            'avp_ip': cfg['input'].get('ip') if input_mode == 'live' else None,
        }), flush=True)
        return

    # Each side has its own optimizer, alignment, tool frame and IK state.
    retargeters = {side: _retargeter(config) for side, config in configs.items()}
    buses, hands, controllers = {}, {}, {}
    scene = device = record = motion_record = camera_record = hardware_log = None
    hardware_capture = None
    control = PipeControl() if args.control_pipe else None
    try:
        if control and control.stopping.is_set():
            return

        if args.mujoco:
            from avp_robot_teleop.hardware.piper_mujoco import PiperMujocoBackend, PiperMujocoScene
            sim_cfg = dict(cfg.get('simulation', {}))
            sim_cfg.setdefault('model_path', str(ROOT / 'assets/piper/scene.xml'))
            if args.dual:
                scene = PiperMujocoScene(viewer=not args.headless, **sim_cfg,
                                         inspire_model_path=inspire_paths.get(right_side),
                                         left_inspire_model_path=inspire_paths.get('left'),
                                         base_spacing_m=args.base_spacing_m,
                                         kinematics=kinematics_factory() if kinematics_factory else None)
        for side, bus_cfg in bus_configs.items():
            if kinematics_factory:
                bus_cfg['kinematics'] = kinematics_factory()
            if args.mujoco:
                buses[side] = PiperMujocoBackend(
                    viewer=not args.headless, **sim_cfg, **bus_cfg,
                    scene=scene if args.dual else None, prefix=f'{side}_' if args.dual else '',
                    inspire_model_path=inspire_paths.get(side))
            else:
                buses[side] = PiperBackend(dry_run=dry_run, **bus_cfg)

        bus = buses[right_side]
        if args.mujoco and scene is None:
            scene = bus.scene
        if inspire_paths:
            from avp_robot_teleop.hardware.inspire_mujoco import InspireMujocoOutput
            for side in inspire_paths:
                hands[side] = InspireMujocoOutput(buses[side], retargeters[side].optimizer)
        mode_name = "MUJOCO" if args.mujoco else ("DRY RUN" if dry_run else "REAL HARDWARE")
        hand_names = {side: 'inspire_mujoco' if side in inspire_paths else kind
                      for side, kind in output_types.items()}
        description = (f'left={hand_names["left"]}, right={hand_names["right"]}' if args.dual
                       else f'hand={hand_names[right_side]}')
        selected_ik = 'flange_twist' if args.flange_twist else ik_name
        print(f'Mode: {mode_name}; {description}; IK={selected_ik}')
        if control:
            control.report('ik', name=selected_ik)
        if control and args.real:
            control.report('startup', stage='robot')
        for side, config in configs.items():
            if side not in hands:
                optimizer = retargeters[side].optimizer
                names = optimizer.robot.dof_joint_names
                hands[side] = create_hand_output(
                    config['hand']['output'], buses[side], dry_run,
                    joint_names=[names[i] for i in optimizer.independent_indices])
            controllers[side] = controller_factory(config, buses[side], retargeters[side], hands[side])

        if args.record_hardware is not None:
            from .real_capture import RealCapture
            hardware_capture = RealCapture(controllers, output_types)
            hardware_log = args.record_hardware.open('x', encoding='utf-8', buffering=1)

        # The shared MuJoCo scene connects once. Real Piper ports are independent.
        for arm_bus in ((bus,) if args.mujoco else buses.values()):
            if control and control.stopping.is_set():
                return
            arm_bus.connect()
        homed = False
        if not (args.dual and args.real):
            for side, config in configs.items():
                startup = dict(config['arm'].get('startup', {}))
                if startup.pop('home_on_start', False):
                    startup_label = "simulation" if args.mujoco else ("virtual" if dry_run else "REAL ARM")
                    if args.dual:
                        startup_label += f', {side}'
                    print(f'Startup MoveJ ({startup_label}): '
                          f'{startup["safe_start_joints_deg"]} deg', flush=True)
                    if control:
                        if control.stopping.is_set():
                            return
                        if input_mode == 'live':
                            control.report('startup', stage='home', side=side)
                        startup['cancelled'] = control.stopping.is_set
                    buses[side].move_to_start(**startup)
                    homed = True
        if homed:
            print('Startup posture reached; waiting for teleoperation alignment.', flush=True)
        if control and control.stopping.is_set():
            return
        if input_mode == 'replay':
            device = VisionProReplay(replay_path)
        elif input_mode == 'live':
            input_cfg = {key: value for key, value in cfg['input'].items()
                         if key not in ('type', 'hand_side', 'path')}
            avp_ip = input_cfg.get('ip', '192.168.50.127')
            print(f'Connecting to Vision Pro at {avp_ip}', flush=True)
            if control:
                control.report('startup', stage='avp', ip=avp_ip)
            device = VisionPro(**input_cfg)
        if args.record:
            # Exclusive create prevents accidentally destroying earlier recordings.
            record = open(args.record, 'x', encoding='utf-8')
        if args.record_motion:
            motion_record = open(args.record_motion, 'x', encoding='utf-8', buffering=1)
        if args.record_cameras is not None:
            from avp_robot_teleop.hardware.mujoco_camera_recording import MujocoCameraRecording
            names = ('scene', 'left_wrist', 'right_wrist') if args.dual else ('scene', 'wrist')
            camera_record = MujocoCameraRecording(
                scene, args.record_cameras, names,
                controllers=controllers.values())
            camera_record.start()
            print(f'Recording MuJoCo cameras to {args.record_cameras}', flush=True)
        print('Commands + Enter: s=start/re-align, p=pause, q=quit')
        periods = {side: 1 / config['runtime']['control_hz'] for side, config in configs.items()}
        period = min(periods.values())
        next_tick = dict.fromkeys(configs, time.monotonic())
        n, recorded, previous_states = 0, None, {}
        previous_tracking = None
        while True:
            if control and control.stopping.is_set():
                break
            if camera_record is not None:
                camera_record.check()
            if scene is not None:
                scene.sync()
                if not scene.is_running:
                    break
            tick = time.monotonic()
            key = control.poll() if control else None
            if not control and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.readline().strip().lower()
            if key == 'q':
                break
            if control and input_mode == 'replay' and not args.auto_start:
                replay_running = key == 's' or (
                    key != 'p' and all(c.state == 'following' for c in controllers.values()))
                device.pause_clock(not replay_running)
                frame = device.get_tracking_frame() if replay_running else None
            else:
                frame = demo_frame(n, tick) if input_mode == 'demo' else device.get_tracking_frame()
            if input_mode == 'live':
                now = time.monotonic()
                tracking = {side: controller._fresh(frame, now) for side, controller in controllers.items()}
                if tracking != previous_tracking:
                    previous_tracking = tracking
                    sides = ', '.join(side for side, valid in tracking.items() if valid)
                    print(f'AVP {avp_ip}: fresh hand tracking: {sides or "none"}', flush=True)
                    if control:
                        control.report('tracking', ip=avp_ip, valid=tracking)
            if record and frame is not None and frame.sequence != recorded:
                record.write(json.dumps(serializable(frame)) + '\n'); record.flush()
                recorded = frame.sequence
            if key == 'p':
                for controller in controllers.values():
                    controller.pause()

            auto_align = ((input_mode == 'demo' and n == 0)
                          or (args.auto_start and all(
                              c.state == 'waiting' and c._fresh(frame, time.monotonic())
                              for c in controllers.values())))
            aligned = False
            if key == 's' or auto_align:
                try:
                    if args.dual:
                        for side, controller in controllers.items():
                            issue = controller._tracking_issue(frame, time.monotonic())
                            if issue is not None:
                                raise ValueError(f'{side}: {issue}')
                            if args.real and buses[side].get_joint_position() is None:
                                raise ValueError(f'{side}: cannot align without fresh robot feedback')
                    for controller in controllers.values():
                        controller.start(frame)
                    aligned = True
                except (ValueError, RuntimeError) as exc:
                    if args.dual:
                        for controller in controllers.values():
                            if controller.state == 'following':
                                controller.pause(f'Dual alignment interrupted: {exc}')
                    if auto_align:
                        raise
                    print(f'Cannot start: {exc}')
                    if control:
                        control.report('command_error', command='s', reason=str(exc))

            if args.dual and any(c.state == 'following' for c in controllers.values()):
                for side, controller in controllers.items():
                    issue = controller._tracking_issue(frame, time.monotonic())
                    if issue is None and args.real and buses[side].get_joint_position() is None:
                        issue = 'robot feedback stale'
                    if issue is not None:
                        for active in controllers.values():
                            if active.state == 'following':
                                active.pause(f'{side}: {issue}; re-align both arms')
                        break

            sent = dict.fromkeys(controllers, False)
            for side, controller in controllers.items():
                if not args.dual or tick >= next_tick[side]:
                    next_tick[side] = max(next_tick[side] + periods[side], tick)
                    sent[side] = controller.step(frame)
                    if args.dual and controller.state in ('paused', 'fault'):
                        for active in controllers.values():
                            if active.state == 'following':
                                active.pause(f'{side} {controller.state}: {controller.reason}')
            if hardware_capture is not None:
                hardware_log.write(json.dumps(hardware_capture.sample(), allow_nan=False) + '\n')
            for side, controller in controllers.items():
                if motion_record is not None:
                    sample = motion_sample(controller, frame, sent[side], aligned)
                    if args.dual:
                        sample['arm_side'] = side
                        sample['control_cycle'] = n
                    motion_record.write(json.dumps(sample) + '\n')
                state = (controller.state, controller.reason)
                prefix = f'[{side}] ' if args.dual else ''
                if state != previous_states.get(side):
                    print(f'{prefix}{state[0]}: {state[1]}')
                    previous_states[side] = state
                    if control:
                        control.report('state', side=side, state=state[0], reason=state[1])
                if controller.state == 'fault':
                    raise RuntimeError(prefix + controller.reason)
            n += 1
            if args.max_frames and n >= args.max_frames:
                break
            if input_mode == 'replay' and device.finished:
                break
            time.sleep(max(0, period - (time.monotonic() - tick)))
        for side, controller in controllers.items():
            prefix = f'[{side}] ' if args.dual else ''
            joints = buses[side].get_joint_position()
            print(f'{prefix}Cycles: {n}; state={controller.state}; '
                  f'arm_rad={None if joints is None else np.round(joints, 4)}')
    except KeyboardInterrupt:
        print('Stopping')
    except Exception as exc:
        if control:
            control.report('error', reason=str(exc))
        raise
    finally:
        with ExitStack() as cleanup:
            if camera_record is not None:
                cleanup.callback(camera_record.close)
            if record is not None:
                cleanup.callback(record.close)
            if hardware_log is not None:
                cleanup.callback(hardware_log.close)
            if motion_record is not None:
                cleanup.callback(motion_record.close)
            if device is not None:
                cleanup.callback(device.close)
            if args.dual and scene is not None:
                cleanup.callback(scene.close)
            for side, arm_bus in buses.items():
                cleanup.callback(arm_bus.close)
                if side in hands:
                    cleanup.callback(hands[side].close)
            for controller in controllers.values():
                if controller.state == 'following':
                    cleanup.callback(controller.pause, 'Application exit')
            if camera_record is not None:
                camera_record.stop_capture()
                if control:
                    control.report('rendering')
                print('Rendering MuJoCo camera videos...', flush=True)


if __name__ == '__main__':
    main()
