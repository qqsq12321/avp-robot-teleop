"""Two Piper arm ports share physics but address independent joints."""
from pathlib import Path
import unittest

import numpy as np

from avp_robot_teleop.hardware.inspire_mujoco import InspireMujocoOutput
from avp_robot_teleop.teleop.cli import _retargeter
from avp_robot_teleop.teleop.config import load_profile
from avp_robot_teleop.hardware.piper_mujoco import PiperMujocoBackend, PiperMujocoScene


ASSETS = Path(__file__).resolve().parents[1] / 'avp_robot_teleop/resources/assets'


class DualMujocoTest(unittest.TestCase):
    def test_shared_scene_and_separate_actuators(self):
        scene = PiperMujocoScene(ASSETS / 'piper/scene.xml', viewer=False, base_spacing_m=.72)
        left = PiperMujocoBackend(scene=scene, prefix='left_')
        right = PiperMujocoBackend(scene=scene, prefix='right_')
        try:
            self.assertIs(left.data, right.data)
            names = {scene.model.camera(i).name for i in range(scene.model.ncam)}
            self.assertEqual(names, {'scene', 'left_wrist', 'right_wrist'})
            for side, arm, y in (('left', left, .36), ('right', right, -.36)):
                wrist_camera = scene.model.camera(f'{side}_wrist').id
                self.assertEqual(scene.model.cam_bodyid[wrist_camera], arm.flange_body)
                base = scene.model.body(f'{side}_base_link').id
                np.testing.assert_allclose(scene.data.xpos[base], [0, y, 0])
                q = scene.data.qpos[arm.arm_qpos]
                np.testing.assert_allclose(
                    scene.data.xpos[arm.flange_body] - scene.data.xpos[base],
                    arm.kinematics.forward_kinematics(q)[:3, 3], atol=1e-8)
            left.connect()
            left.enable()
            before = scene.data.ctrl[right.arm_actuators].copy()
            q = left.get_joint_position()
            q[0] += .08
            left.send_arm(q)
            left.send_gripper(.03)
            np.testing.assert_array_equal(scene.data.ctrl[right.arm_actuators], before)
            self.assertEqual(scene.data.ctrl[right.gripper_actuator], 0.)
            np.testing.assert_array_equal(scene.data.ctrl[left.arm_actuators], q)
            self.assertAlmostEqual(float(scene.data.ctrl[left.gripper_actuator]), .015)
        finally:
            left.close()
            right.close()
            scene.close()

    def test_both_inspire_hands_use_side_specific_geometry_and_actuators(self):
        paths = {side: ASSETS / f'inspire_hand/inspire_hand_{side}_mujoco.xml'
                 for side in ('left', 'right')}
        scene = PiperMujocoScene(
            ASSETS / 'piper/scene.xml', viewer=False, base_spacing_m=.60,
            inspire_model_path=paths['right'], left_inspire_model_path=paths['left'])
        try:
            hands = {}
            for side in paths:
                arm = PiperMujocoBackend(scene=scene, prefix=f'{side}_',
                                         inspire_model_path=paths[side])
                profile = load_profile(ASSETS.parent / 'config/profiles/piper_inspire.yaml')
                profile['input']['hand_side'] = side
                hands[side] = InspireMujocoOutput(arm, _retargeter(profile).optimizer)
                camera_id = scene.model.camera(f'{side}_wrist').id
                self.assertEqual(scene.model.cam_bodyid[camera_id], arm.flange_body)
                palm_id = scene.model.body(f'{side}_inspire_palm').id
                self.assertEqual(scene.model.body_parentid[palm_id], arm.flange_body)
                joint = scene.model.joint(f'{side}_index_proximal_joint')
                np.testing.assert_array_equal(joint.axis, [0, 0, -1 if side == 'left' else 1])

            left, right = hands['left'], hands['right']
            self.assertEqual(np.intersect1d(left.actuator_ids, right.actuator_ids).size, 0)
            left.bus.connect()
            left.bus.enable()
            before = scene.data.ctrl[right.actuator_ids].copy()
            left.send(np.full(6, .2), left.independent_names)
            np.testing.assert_array_equal(scene.data.ctrl[right.actuator_ids], before)
            self.assertTrue(np.any(scene.data.ctrl[left.actuator_ids]))
        finally:
            scene.close()
