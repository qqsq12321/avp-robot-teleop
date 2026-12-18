"""Drive the Inspire MuJoCo position actuators from existing named retargets."""

import numpy as np


class InspireMujocoOutput:
    def __init__(self, bus, optimizer):
        self.bus = bus
        self.optimizer = optimizer
        names = optimizer.robot.dof_joint_names
        self.independent_names = [names[i] for i in optimizer.independent_indices]
        # Resolve the joint transmissions rather than assuming actuator order
        # matches the retargeter's URDF order.
        actuators = {}
        for index in range(bus.model.nu):
            joint = bus.model.actuator_trnid[index, 0]
            if joint >= 0:
                actuators[bus.model.joint(joint).name] = index
        try:
            self.actuator_ids = np.array([actuators[bus.prefix + name] for name in names])
        except KeyError as exc:
            raise ValueError(f'Inspire MuJoCo model has no actuator for {exc.args[0]}') from exc

    def send(self, qpos, joint_names):
        values = np.asarray(qpos, dtype=float)
        if values.shape != (len(joint_names),) or not np.isfinite(values).all():
            raise ValueError('Invalid Inspire joint target')
        targets = dict(zip(joint_names, values))
        independent = np.array([targets[name] for name in self.independent_names])
        expanded = self.optimizer.expand_to_full_qpos(independent)
        self.bus.send_inspire(self.actuator_ids, expanded)

    def close(self):
        pass
