import contextlib
import io
import json
import time
import unittest
from unittest.mock import patch

from avp_robot_teleop.teleop import cli
from avp_robot_teleop.teleop.inputs import demo_frame


class LiveLinkStatusTest(unittest.TestCase):
    def test_default_ik_and_explicit_legacy_options(self):
        for profile in ('piper_gripper', 'piper_inspire'):
            for flags, expected in (([], 'diffik'), (['--ik', 'sdbrain'], 'sdbrain'),
                                    (['--ik', 'diffik'], 'diffik'),
                                    (['--flange-twist'], 'diffik')):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    cli.main(['--profile', profile, '--describe-config', *flags])
                self.assertEqual(json.loads(out.getvalue())['ik'], expected)

    def test_single_real_builtin_selects_matching_hand_and_hardware(self):
        loader = cli.load_profile

        def calibrated(*args, **kwargs):
            config = loader(*args, **kwargs)
            config['runtime']['calibration_verified'] = True
            return config

        with patch.object(cli, 'load_profile', side_effect=calibrated), \
                patch.object(cli, 'PiperBackend') as backend:
            for profile in ('piper_gripper', 'piper_inspire'):
                for side in ('left', 'right'):
                    with self.subTest(profile=profile, side=side), contextlib.redirect_stdout(io.StringIO()) as out:
                        cli.main(['--real', '--profile', profile, '--arm-side', side, '--describe-config'])
                        devices = json.loads(out.getvalue())['devices']
                        self.assertEqual(list(devices), [side])
                        self.assertEqual(devices[side]['can_name'], 'can_' + side)
                        if profile == 'piper_inspire':
                            expected = loader(cli.ROOT / f'config/profiles/{profile}.yaml',
                                              real_side=side)['hand']['output']['device']
                            self.assertEqual(devices[side]['serial_device'], expected)
            backend.assert_not_called()

    def test_single_real_explicit_config_must_match_requested_side(self):
        path = cli.ROOT / 'config/profiles/piper_gripper.yaml'
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            cli.main(['--real', '--config', str(path), '--arm-side', 'left', '--describe-config'])
        self.assertIn('input.hand_side=right must match --arm-side left', err.getvalue())

    def test_single_real_builtin_reports_side_calibration_key(self):
        loader = cli.load_profile
        def uncalibrated(*args, **kwargs):
            config = loader(*args, **kwargs)
            config['runtime']['calibration_verified'] = False
            return config
        with patch.object(cli, 'load_profile', side_effect=uncalibrated), \
                contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            cli.main(['--real', '--profile', 'piper_gripper', '--arm-side', 'left', '--describe-config'])
        self.assertIn('real_sides.left.runtime.calibration_verified=true', err.getvalue())

    def test_dry_run_reports_resolved_ip_and_fresh_selected_hand(self):
        connection = []
        def vision_pro(**kwargs):
            connection.append(kwargs['ip'])

            class Input:
                def get_tracking_frame(self):
                    return demo_frame(1, time.monotonic())

                def close(self):
                    pass

            return Input()

        with patch.object(cli, 'VisionPro', side_effect=vision_pro), contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main(['--dry-run', '--input', 'live', '--arm-side', 'left',
                      '--avp-ip', '192.168.1.23', '--max-frames', '1'])
        self.assertEqual(connection, ['192.168.1.23'])
        self.assertIn('Connecting to Vision Pro at 192.168.1.23', out.getvalue())
        self.assertIn('fresh hand tracking: left', out.getvalue())
