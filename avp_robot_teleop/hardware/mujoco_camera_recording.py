"""Sample MuJoCo state during teleop and render both camera views on exit."""
from contextlib import ExitStack
import json
from pathlib import Path
import threading
import time

import numpy as np


class MujocoCameraRecording:
    FPS = 30
    SIZE = (640, 480)

    def __init__(self, scene, output_dir, camera_names=('scene', 'wrist'), *, controllers=None):
        import cv2

        self.scene = scene
        self.controllers = tuple(controllers or ())
        self.camera_names = camera_names
        self.cv2 = cv2
        self.output_dir = Path(output_dir)
        self._stop = threading.Event()
        self.error = None
        self.samples = []
        self.state_spec = scene.mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size = scene.mujoco.mj_stateSize(scene.model, self.state_spec)
        self.thread = threading.Thread(target=self._sample_loop, name='piper-camera-capture')

    def start(self):
        for name in self.camera_names:
            self.scene.model.camera(name)
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self._sample()
        self.thread.start()

    def _sample(self):
        state = np.empty(self.state_size)
        host_ns, sim_time = self.scene.capture_camera_state(state, self.state_spec)
        following = bool(self.controllers) and all(
            c.state == 'following' and c.last_sequence is not None for c in self.controllers)
        self.samples.append((state, host_ns, sim_time, following))

    def _sample_loop(self):
        try:
            period = 1 / self.FPS
            deadline = time.monotonic() + period
            while not self._stop.wait(max(0., deadline - time.monotonic())):
                self._sample()
                deadline += period
                if deadline <= time.monotonic():
                    deadline = time.monotonic() + period
        except Exception as exc:
            self.error = exc

    def check(self):
        if self.error is not None:
            raise RuntimeError(f'MuJoCo camera capture failed: {self.error}') from self.error

    def stop_capture(self):
        self._stop.set()
        if self.thread.ident is not None:
            self.thread.join()

    def close(self):
        self.stop_capture()
        self.check()
        if self.samples:
            self._render()

    def _render(self):
        cv2 = self.cv2
        mujoco = self.scene.mujoco
        model = self.scene.model
        snapshot = mujoco.MjData(model)
        width, height = self.SIZE
        codec = cv2.VideoWriter_fourcc(*'mp4v')
        option = mujoco.MjvOption()
        option.geomgroup[3] = 0  # use the arm's visual geometry
        with ExitStack() as stack:
            renderer = stack.enter_context(mujoco.Renderer(model, width=width, height=height))
            log = stack.enter_context((self.output_dir / 'frames.jsonl').open('x', encoding='utf-8'))
            writers = {}
            for name in self.camera_names:
                path = self.output_dir / f'{name}.mp4'
                writer = cv2.VideoWriter(str(path), codec, self.FPS, self.SIZE)
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f'Cannot open video writer: {path}')
                writers[name] = writer

            for frame_index, (state, host_ns, sim_time, following) in enumerate(self.samples):
                mujoco.mj_setState(model, snapshot, state, self.state_spec)
                mujoco.mj_forward(model, snapshot)
                for name, writer in writers.items():
                    renderer.update_scene(snapshot, camera=name, scene_option=option)
                    writer.write(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))
                row = {'frame_index': frame_index, 't_monotonic_ns': host_ns,
                       'sim_time_s': sim_time}
                if self.controllers:
                    names, state, action = [], [], []
                    for controller in self.controllers:
                        arm_names, arm_state, arm_action = self._joint_sample(model, snapshot, controller)
                        prefix = f'{controller.side}_' if len(self.controllers) > 1 else ''
                        names.extend(prefix + name for name in arm_names)
                        state.extend(arm_state)
                        action.extend(arm_action)
                    row.update(joint_names=names, state=state, action=action, following=following)
                    if len(self.controllers) == 1:
                        row['arm_side'] = self.controllers[0].side
                log.write(json.dumps(row, allow_nan=False) + '\n')

    @staticmethod
    def _joint_sample(model, snapshot, controller):
        bus = controller.bus
        names = [f'q{i}' for i in range(1, 7)]
        state = snapshot.qpos[bus.arm_qpos].tolist()
        action = snapshot.ctrl[bus.arm_actuators].tolist()
        if bus.gripper_actuator is not None:
            names.append('gripper_opening_m')
            left, right = snapshot.qpos[bus.finger_qpos]
            state.append(float(left - right))
            action.append(float(2 * snapshot.ctrl[bus.gripper_actuator]))
        else:
            names.extend(controller.names)
            output = controller.hand_output
            for index, name in zip(controller.indices, controller.names):
                actuator = output.actuator_ids[index]
                joint = model.joint(bus.prefix + name).id
                state.append(float(snapshot.qpos[model.jnt_qposadr[joint]]))
                action.append(float(snapshot.ctrl[actuator]))
        return names, state, action
