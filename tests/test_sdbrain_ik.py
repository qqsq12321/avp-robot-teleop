from pathlib import Path
import unittest
from unittest.mock import Mock

try:
    import casadi
except ImportError:
    casadi = None

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

from avp_robot_teleop.hardware.urdf_piper_kinematics import UrdfPiperKinematics
from avp_robot_teleop.hardware.piper_mujoco import PiperMujocoBackend, PiperMujocoScene


@unittest.skipIf(casadi is None, 'Optional CasADi dependency not installed')
class SdbrainIKTest(unittest.TestCase):
    def setUp(self):
        from avp_robot_teleop.teleop.sdbrain_ik import SdbrainPoseIK
        self.k = UrdfPiperKinematics()
        self.tool = np.eye(4)
        self.tool[2, 3] = .20
        self.solver = SdbrainPoseIK(self.k, self.tool)

    def test_log6_matches_pinocchio_and_solution_stays_inside_urdf_limits(self):
        rng = np.random.default_rng(4)
        for _ in range(12):
            q = rng.uniform(self.k.joint_min, self.k.joint_max)
            target = np.eye(4)
            target[:3, :3] = Rotation.random(random_state=rng).as_matrix()
            target[:3, 3] = rng.uniform(-.4, .4, 3)
            error = np.asarray(self.solver.error(q, target)).reshape(-1)
            expected = pin.log6(pin.SE3(self.k.forward_kinematics(q) @ self.tool).inverse()
                                * pin.SE3(target)).vector
            np.testing.assert_allclose(error, expected, atol=1e-7)
        seed = np.array([.2, 1.3, -1.1, .1, .7, .2])
        target = self.k.forward_kinematics(seed) @ self.tool
        result = self.solver.solve(target, seed)
        self.assertIsNotNone(result)
        self.k.require_joint_limits(result, context='test')

    def test_full_pose_controller_passes_target_directly_without_workspace_or_smoothing(self):
        from avp_robot_teleop.teleop.sdbrain_ik import SdbrainIKController
        controller = object.__new__(SdbrainIKController)
        controller.last_q = np.zeros(6)
        controller.bus = Mock(kinematics=self.k)
        controller.solver = Mock()
        requested = np.eye(4)
        requested[2, 3] = 1.5
        command = np.array([.2, 1.3, -1.1, .1, .7, .2])
        controller.solver.solve.return_value = command
        result, _ = controller._arm_command(requested, .01)
        np.testing.assert_array_equal(result, command)
        np.testing.assert_array_equal(controller.solver.solve.call_args.args[0], requested)

    def test_following_accepts_lagged_robot_feedback_for_both_solvers(self):
        from avp_robot_teleop.teleop import cli
        from avp_robot_teleop.teleop.inputs import demo_frame
        from avp_robot_teleop.teleop.sdbrain_ik import SdbrainIKController
        from avp_robot_teleop.teleop.differential_ik import DifferentialIKController

        for ik, controller_class in (('sdbrain', SdbrainIKController),
                                     ('diffik', DifferentialIKController)):
            with self.subTest(ik=ik):
                config = cli.load_profile(cli.ROOT / 'config/profiles/piper_gripper.yaml', ik=ik)
                bus = cli.PiperBackend(dry_run=True, kinematics=self.k if ik == 'sdbrain' else None, **{
                    k: v for k, v in config['transports']['piper_bus'].items() if k != 'type'
                })
                # Use real hand mapping and stationary virtual feedback, like a robot
                # that has yet to reach the previous command after receiving it.
                controller = controller_class(config, bus, cli._retargeter(config), Mock(),
                                              clock=lambda: 1.)
                frame = demo_frame(1, 1.)
                controller.start(frame)
                original = bus.get_joint_position()
                controller.last_q = original.copy()
                controller.last_q[0] += .5
                target = controller.last_q.copy()
                controller._arm_command = Mock(return_value=(target, np.zeros(6)))
                self.assertTrue(controller.step(demo_frame(2, 1.)))
                self.assertEqual(controller.state, 'following')
                np.testing.assert_allclose(bus.get_joint_position(), target)

    def test_alignment_and_following_accept_measured_joint_overshoot(self):
        from avp_robot_teleop.teleop import cli
        from avp_robot_teleop.teleop.inputs import demo_frame
        from avp_robot_teleop.teleop.sdbrain_ik import SdbrainIKController
        from avp_robot_teleop.teleop.differential_ik import DifferentialIKController

        for ik, controller_class in (('sdbrain', SdbrainIKController),
                                     ('diffik', DifferentialIKController)):
            with self.subTest(ik=ik):
                config = cli.load_profile(cli.ROOT / 'config/profiles/piper_gripper.yaml', ik=ik)
                bus = cli.PiperBackend(dry_run=True, kinematics=self.k if ik == 'sdbrain' else None,
                                       initial_joints_deg=[0, 60, -60, 0, 69.976, 0])
                measured = bus.get_joint_position()
                controller = controller_class(config, bus, cli._retargeter(config), Mock(),
                                              clock=lambda: 1.)
                controller.start(demo_frame(1, 1.))
                np.testing.assert_allclose(controller.mapper.flange0,
                                           bus.kinematics.forward_kinematics(measured))
                self.assertEqual(controller.last_q[4], bus.kinematics.joint_max[4])
                command = controller.last_q.copy()
                controller._arm_command = Mock(return_value=(command, np.zeros(6)))
                self.assertTrue(controller.step(demo_frame(2, 1.)))
                self.assertEqual(controller.state, 'following')
                bus.kinematics.require_joint_limits(bus.get_joint_position(), context='test')

    def test_diffik_has_no_per_frame_increment_cap(self):
        from avp_robot_teleop.hardware.piper_kinematics import PiperKinematics
        from avp_robot_teleop.teleop.differential_ik import DifferentialIKController
        from types import SimpleNamespace

        k = PiperKinematics()
        controller = object.__new__(DifferentialIKController)
        controller.bus = SimpleNamespace(kinematics=k)
        controller.mapper = SimpleNamespace(tool=self.tool)
        controller.last_q = np.array([0., 1., -1., .1, .7, .2])
        target_q = controller.last_q.copy()
        target_q[0] += .4
        target = k.forward_kinematics(target_q) @ self.tool
        result, _ = controller._arm_command(target, 1 / 60)
        self.assertGreater(abs(result[0] - controller.last_q[0]), .05)
        k.require_joint_limits(result, context='test')

    def test_mujoco_uses_the_same_urdf_flange_frame(self):
        root = Path(__file__).resolve().parents[1] / 'avp_robot_teleop/resources/assets/piper'
        scene = PiperMujocoScene(root / 'scene.xml', viewer=False, kinematics=self.k)
        bus = PiperMujocoBackend(scene=scene, kinematics=self.k)
        q = np.array([.1, .7, -.4, .1, .5, -.2])
        scene.data.qpos[bus.arm_qpos] = q
        scene.mujoco.mj_forward(scene.model, scene.data)
        pose = self.k.forward_kinematics(q)
        np.testing.assert_allclose(scene.data.xpos[bus.flange_body], pose[:3, 3], atol=1e-8)
        np.testing.assert_allclose(scene.data.xmat[bus.flange_body].reshape(3, 3),
                                   pose[:3, :3], atol=1e-8)
