"""Six-axis kinematics for the sdbrain full-pose IK route."""
from pathlib import Path

import numpy as np
import pinocchio as pin

from .piper_kinematics import PiperKinematics


DEFAULT_URDF = Path(__file__).resolve().parents[1] / 'resources/assets/piper/sdbrain_piper.urdf'


class UrdfPiperKinematics(PiperKinematics):
    def __init__(self, path=DEFAULT_URDF):
        self.model = pin.buildModelFromUrdf(str(path))
        expected = [f'joint{i}' for i in range(1, 7)]
        if list(self.model.names)[1:] != expected or self.model.nq != 6:
            raise ValueError('Expected the six-axis Piper URDF joint order')
        self.data = self.model.createData()
        self.joint_min = self.model.lowerPositionLimit.copy()
        self.joint_max = self.model.upperPositionLimit.copy()
        self.joint_placements = [self.model.jointPlacements[index].homogeneous.copy()
                                 for index in range(1, 7)]
        for index in range(1, 7):
            if self.model.joints[index].shortname() != 'JointModelRZ':
                raise ValueError('Expected Piper revolute Z-axis joints')

    def joint_frames_at_zero(self):
        pin.forwardKinematics(self.model, self.data, np.zeros(6))
        return [self.data.oMi[index].homogeneous.copy() for index in range(1, 7)]

    def forward_kinematics(self, q):
        pin.forwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        return self.data.oMi[6].homogeneous.copy()
