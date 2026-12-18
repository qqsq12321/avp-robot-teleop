import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from avp_robot_teleop.teleop.cartesian import ArmMapper, smooth_tcp
from avp_robot_teleop.teleop.cli import motion_sample
from avp_robot_teleop.teleop.inputs import TrackingFrame


class MotionLoggingTest(unittest.TestCase):
    def test_pose_smoothing_has_only_time_constants(self):
        initial = np.eye(4)
        target = np.eye(4)
        target[:3, 3] = [2., 0, 0]
        target[:3, :3] = Rotation.from_euler('z', 120, degrees=True).as_matrix()
        result = smooth_tcp(initial, target, .2, .05, .2)
        np.testing.assert_allclose(result[:3, 3], [2 * (1 - np.exp(-4)), 0, 0])
        np.testing.assert_allclose(Rotation.from_matrix(result[:3, :3]).as_rotvec(degrees=True),
                                   [0, 0, 120 * (1 - np.exp(-1))])
        np.testing.assert_allclose(smooth_tcp(initial, target, .2, 0, 0), target)

    def test_relative_flange_and_input_use_robot_base_axes(self):
        axes = Rotation.from_euler('z', 90, degrees=True).as_matrix()
        tool = np.eye(4)
        tool[:3, 3] = [0, 0, .2]
        ref = np.eye(4)
        flange = np.eye(4)
        flange[:3, 3] = [.2, 0, .3]
        mapper = ArmMapper(axes, tool, position_scale=.25)
        mapper.reset(ref, flange)

        wrist = np.eye(4)
        wrist[:3, 3] = [.1, 0, 0]
        wrist[:3, :3] = Rotation.from_euler('x', 30, degrees=True).as_matrix()
        actual = flange.copy()
        actual[:3, 3] += [0, .04, 0]
        actual[:3, :3] = Rotation.from_euler('y', 25, degrees=True).as_matrix()
        bus = SimpleNamespace(get_joint_position=lambda: np.zeros(6),
                              kinematics=SimpleNamespace(forward_kinematics=lambda q: actual),
                              last_arm_command_rad=np.full(6, .099))
        controller = SimpleNamespace(
            bus=bus, mapper=mapper, side='right', state='following', reason='Tracking',
            last_command_tcp=None, last_ik_target_tcp=None, last_q=np.full(6, .1),
            _tracking_issue=lambda frame, now: None,
        )
        frame = TrackingFrame(3, 1., None, {'right': wrist}, {}, {'right': True})

        sample = motion_sample(controller, frame, sent=True, aligned=False)
        np.testing.assert_allclose(sample['target_joints_rad'], [.1] * 6)
        np.testing.assert_allclose(sample['last_sent_joints_rad'], [.099] * 6)
        np.testing.assert_allclose(sample['joint_tracking_error_rad'], [.1] * 6)
        np.testing.assert_allclose(sample['wrist_delta_m_in_base'], [0, .1, 0], atol=1e-12)
        np.testing.assert_allclose(sample['target_tcp_delta_m'], [0, .025, 0], atol=1e-12)
        np.testing.assert_allclose(sample['actual_flange_delta_m'], [0, .04, 0], atol=1e-12)
        np.testing.assert_allclose(sample['wrist_delta_rotvec_deg_in_base'], [0, 30, 0], atol=1e-12)
        np.testing.assert_allclose(sample['actual_flange_delta_rotvec_deg'], [0, 25, 0], atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(sample['wrist_quat_xyzw']).as_matrix(), wrist[:3, :3])
        np.testing.assert_allclose(Rotation.from_quat(sample['actual_flange_quat_xyzw']).as_matrix(), actual[:3, :3])
