from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from avp_robot_teleop.hardware.piper_backend import PiperBackend


class PiperLimitTest(unittest.TestCase):
    def setUp(self):
        self.bus = PiperBackend(dry_run=False)
        self.bus.interface = Mock()
        self.bus._enabled = True

    def test_fractional_limits_are_rounded_into_the_allowed_wire_interval(self):
        k = self.bus.kinematics
        for endpoint in (k.joint_min, k.joint_max):
            self.bus.send_arm(endpoint)
            wire = self.bus.interface.JointCtrl.call_args.args
            angles = np.deg2rad(np.asarray(wire) / 1000.)
            self.assertTrue(np.all(angles >= k.joint_min))
            self.assertTrue(np.all(angles <= k.joint_max))
            np.testing.assert_array_equal(self.bus.last_arm_command_rad, angles)

    def test_hold_projects_measured_overshoot_to_allowed_target(self):
        self.bus.interface.GetArmJointMsgs.return_value = SimpleNamespace(
            time_stamp=1, joint_state=SimpleNamespace(
                joint_1=0, joint_2=60000, joint_3=-60000,
                joint_4=0, joint_5=69976, joint_6=120005))
        measured = self.bus.get_joint_position()
        self.bus.hold()
        wire = np.asarray(self.bus.interface.JointCtrl.call_args.args)
        angles = np.deg2rad(wire / 1000.)
        k = self.bus.kinematics
        self.assertGreater(measured[4], k.joint_max[4])
        self.assertGreater(measured[5], k.joint_max[5])
        self.assertTrue(np.all(angles >= k.joint_min))
        self.assertTrue(np.all(angles <= k.joint_max))
        np.testing.assert_array_equal(wire[:4], [0, 60000, -60000, 0])
        np.testing.assert_array_equal(wire[4:], np.floor(np.rad2deg(k.joint_max[4:]) * 1000))
        np.testing.assert_array_equal(self.bus.last_arm_command_rad, angles)
        interface = self.bus.interface
        self.bus.close()
        interface.DisconnectPort.assert_called_once()
        self.assertIsNone(self.bus.interface)
