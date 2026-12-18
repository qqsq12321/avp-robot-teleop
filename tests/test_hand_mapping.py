import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from avp_robot_teleop import Retargeter
from avp_robot_teleop.teleop.inputs import demo_frame


def make_hand(path, names):
    robot = ET.Element('robot', name='test_hand')
    ET.SubElement(robot, 'link', name='palm')
    fingers = {}
    for index, finger in enumerate(names):
        points = {point: f'{finger}_{point}' for point in ('mcp', 'dip', 'tip')}
        for link in points.values():
            ET.SubElement(robot, 'link', name=link)
        for point, parent, origin, kind in (
            ('mcp', 'palm', f'{.02 - .014 * index} .025 0', 'revolute'),
            ('dip', points['mcp'], '0 .025 0', 'revolute'),
            ('tip', points['dip'], '0 .02 0', 'fixed'),
        ):
            joint = ET.SubElement(robot, 'joint', name=f'{points[point]}_joint', type=kind)
            ET.SubElement(joint, 'parent', link=parent)
            ET.SubElement(joint, 'child', link=points[point])
            ET.SubElement(joint, 'origin', xyz=origin)
            if kind == 'revolute':
                ET.SubElement(joint, 'axis', xyz='1 0 0')
                ET.SubElement(joint, 'limit', lower='0', upper='1', effort='2', velocity='2')
            if point == 'dip':
                ET.SubElement(joint, 'mimic', joint=f'{points["mcp"]}_joint', multiplier='0.5')
        fingers[finger] = points
    ET.ElementTree(robot).write(path)
    return fingers


class HandMappingTest(unittest.TestCase):
    def test_two_to_five_fingers_and_mimic(self):
        mappings = [('thumb', 'index'), ('thumb', 'index', 'ring'),
                    ('thumb', 'index', 'middle', 'ring'),
                    ('thumb', 'index', 'middle', 'ring', 'pinky')]
        for names in mappings:
            with self.subTest(names=names), tempfile.TemporaryDirectory() as folder:
                path = Path(folder)
                fingers = make_hand(path / 'hand.urdf', names)
                config = {
                    'optimizer': {'type': 'HierarchicalApertureRecoveryOptimizer'},
                    'robot': {'urdf_path': 'hand.urdf', 'origin_link': 'palm', 'fingers': fingers},
                    'retarget': {'flat_objective': {'contact_weight': 0, 'align_active_tip_aperture': True}},
                }
                hand_yaml = path / 'hand.yaml'
                hand_yaml.write_text(yaml.safe_dump(config))
                retargeter = Retargeter.from_yaml(hand_yaml)
                opt = retargeter.optimizer
                self.assertEqual(opt.profile.finger_order, names)
                self.assertEqual(len(opt.independent_indices), len(names))
                self.assertEqual(len(opt.mimic_map), len(names))
                prior = None
                for frame_index in range(12):
                    points = demo_frame(frame_index, 0).landmarks['right'].copy()
                    points[4] = points[8] + np.array([.002 + .001 * frame_index, 0, 0])
                    q = retargeter.retarget(points, apply_filter=False)
                    self.assertTrue(np.isfinite(q).all())
                    for dependent, (source, ratio, offset) in opt.mimic_map.items():
                        self.assertAlmostEqual(float(q[dependent]), float(q[source] * ratio + offset))
                    if prior is not None:
                        self.assertLessEqual(np.max(abs(q - prior)), opt.max_delta + 1e-6)
                    prior = q


if __name__ == '__main__':
    unittest.main()
