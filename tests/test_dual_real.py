"""Exercise the dual hardware CLI with SDK and AVP test doubles."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from avp_robot_teleop.teleop import cli
from avp_robot_teleop.teleop.inputs import demo_frame


class FakePiper:
    def __init__(self, can_name, **kwargs):
        self.can_name = can_name
        self.connected = False
        self.feedback = True
        self.commands = []
        self.joints = [8727, 84498, -70229, 6867, 59919, 2974]

    def ConnectPort(self):
        self.connected = True

    def DisconnectPort(self):
        self.connected = False

    def GetArmJointMsgs(self):
        return SimpleNamespace(
            time_stamp=time.monotonic() if self.feedback else 0,
            joint_state=SimpleNamespace(**{
                f'joint_{i}': angle for i, angle in enumerate(self.joints, 1)
            }),
        )

    def EnableArm(self, *args):
        self.commands.append('enable')

    def MotionCtrl_2(self, *args):
        pass

    def JointCtrl(self, *joints):
        self.commands.append('move')
        self.joints = joints

    def GripperCtrl(self, *args):
        self.commands.append('hand')


class DualRealTest(unittest.TestCase):
    args = ['--dual', '--real', '--config', 'right.yaml',
            '--left-config', 'left.yaml', '--max-frames', '4']

    def profiles(self):
        profile = cli.ROOT / 'config/profiles/piper_gripper.yaml'
        right, left = cli.load_profile(profile), cli.load_profile(profile)
        left['transports']['piper_bus']['can_name'] = 'can_left'
        for config in (right, left):
            config['runtime']['calibration_verified'] = True
        return right, left

    def test_builtin_dual_hardware_profiles_select_independent_ports(self):
        real_loader = cli.load_profile
        for profile in ('piper_gripper', 'piper_inspire'):
            for side in ('left', 'right'):
                config = real_loader(cli.ROOT / f'config/profiles/{profile}.yaml', real_side=side)
                self.assertIs(config['runtime']['calibration_verified'], False)
                self.assertEqual(config['transports']['piper_bus']['can_name'], 'can_' + side)
        def calibrated_fixture(*args, **kwargs):
            config = real_loader(*args, **kwargs)
            config['runtime']['calibration_verified'] = True
            return config
        with patch.object(cli, 'load_profile', side_effect=calibrated_fixture), \
                patch.object(cli, 'PiperBackend') as backend, redirect_stdout(StringIO()) as out:
            cli.main(['--dual', '--real', '--profile', 'piper_inspire', '--describe-config'])
        backend.assert_not_called()
        devices = json.loads(out.getvalue())['devices']
        self.assertEqual(devices['left']['can_name'], 'can_left')
        self.assertEqual(devices['right']['can_name'], 'can_right')
        self.assertNotEqual(devices['left']['serial_device'], devices['right']['serial_device'])

    def test_duplicate_can_fails_before_opening_devices(self):
        right, left = self.profiles()
        left['transports'] = deepcopy(right['transports'])
        err = StringIO()
        with patch.object(cli, 'load_profile', side_effect=(right, left)), \
                patch.object(cli, 'PiperBackend') as backend, \
                patch('sys.stderr', err), self.assertRaises(SystemExit):
            cli.main(self.args)
        self.assertIn('distinct CAN', err.getvalue())
        backend.assert_not_called()

    def test_both_arms_follow_and_pause_when_one_loses_feedback(self):
        right, left = self.profiles()
        backend_class = cli.PiperBackend
        hardware = {}
        reports = []

        def backend_factory(can_name, **kwargs):
            port = hardware[can_name] = FakePiper(can_name)
            return backend_class(can_name=can_name, interface_factory=lambda **opts: port, **kwargs)

        class Input:
            def __init__(self, **options):
                self.sequence = 0

            def get_tracking_frame(self):
                self.sequence += 1
                reports.append({name: tuple(port.commands) for name, port in hardware.items()})
                if self.sequence == 3:
                    hardware['can_right'].feedback = False
                return demo_frame(self.sequence, time.monotonic())

            def close(self):
                pass

        terminal = SimpleNamespace(isatty=lambda: True, readline=lambda: 's\n')
        out = StringIO()
        # On feedback loss close reports that the affected arm cannot accept a
        # measured hold. ExitStack must still close the other port.
        with patch.object(cli, 'load_profile', side_effect=(right, left)), \
                patch.object(cli, 'PiperBackend', side_effect=backend_factory), \
                patch.object(cli, 'VisionPro', Input), \
                patch.object(cli.sys, 'stdin', terminal), \
                patch.object(cli.select, 'select', side_effect=[([terminal], [], []), *[([], [], [])]*3]), \
                redirect_stdout(out), self.assertRaisesRegex(RuntimeError, 'fresh feedback'):
            cli.main(self.args)

        self.assertEqual(reports[0], {'can_left': (), 'can_right': ()})
        for name in ('can_left', 'can_right'):
            self.assertIn('hand', reports[2][name])
            self.assertFalse(hardware[name].connected)
        self.assertEqual(hardware['can_left'].commands.count('hand'), reports[2]['can_left'].count('hand'))
        self.assertEqual(hardware['can_right'].commands.count('hand'), reports[2]['can_right'].count('hand'))
        self.assertIn('[left] paused: right: robot feedback stale', out.getvalue())
        self.assertIn('[right] fault: Hold failed', out.getvalue())

    def test_dual_inspire_routes_packets_to_each_configured_device(self):
        profile = cli.ROOT / 'config/profiles/piper_inspire.yaml'
        right, left = cli.load_profile(profile), cli.load_profile(profile)
        left['transports']['piper_bus']['can_name'] = 'can_left'
        for config, side, hand_id in ((left, 'left', 3), (right, 'right', 5)):
            config['runtime']['calibration_verified'] = True
            config['hand']['output'].update(device=f'/dev/inspire_{side}', hand_id=hand_id)

        backend_class = cli.PiperBackend

        def backend_factory(can_name, **kwargs):
            return backend_class(can_name=can_name, interface_factory=FakePiper, **kwargs)

        class Serial:
            instances = {}

            def __init__(self, device, **options):
                self.packets = []
                self.closed = False
                self.instances[device] = self

            def write(self, packet):
                self.packets.append(bytes(packet))
                return len(packet)

            def close(self):
                self.closed = True

        frames = iter(range(4))

        class Input:
            def __init__(self, **options):
                pass

            def get_tracking_frame(self):
                return demo_frame(next(frames), time.monotonic())

            def close(self):
                pass

        terminal = SimpleNamespace(isatty=lambda: True, readline=lambda: 's\n')
        with patch.object(cli, 'load_profile', side_effect=(right, left)), \
                patch.object(cli, 'PiperBackend', side_effect=backend_factory), \
                patch.object(cli, 'VisionPro', Input), \
                patch.object(cli.sys, 'stdin', terminal), \
                patch.object(cli.select, 'select', side_effect=[([terminal], [], []), *[([], [], [])]*3]), \
                patch.dict(cli.sys.modules, {'serial': SimpleNamespace(Serial=Serial)}), \
                redirect_stdout(StringIO()):
            cli.main(self.args)

        for side, hand_id in (('left', 3), ('right', 5)):
            serial_port = Serial.instances[f'/dev/inspire_{side}']
            self.assertTrue(serial_port.closed)
            self.assertTrue(serial_port.packets)
            self.assertTrue(all(packet[2] == hand_id for packet in serial_port.packets))
