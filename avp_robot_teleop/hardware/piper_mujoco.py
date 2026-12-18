"""MuJoCo plant for the same Piper controller and SDK FK/IK used on hardware.

The Menagerie asset is adapted in memory to the SDK DH chain and limits.
Its inertias, contact geometry and servos are not a calibrated hardware twin.
"""
from pathlib import Path
import copy
import threading
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .piper_backend import PiperBackend
from .piper_kinematics import PiperKinematics


def _attach_inspire(robot, hand_path):
    """Replace the native gripper with an Inspire MJCF, fixed to link6."""
    hand_path = Path(hand_path).resolve()
    hand = ET.parse(hand_path).getroot()
    flange = robot.find('.//body[@name="link6"]')
    for child in list(flange):
        if child.tag in ('body', 'geom'):
            flange.remove(child)
    actuators = robot.find('actuator')
    actuators.remove(actuators.find('*[@name="gripper"]'))
    robot.remove(robot.find('equality'))
    robot.remove(robot.find('keyframe'))

    # Retain the palm's base rotation from the Inspire URDF conversion.
    palm = hand.find('worldbody/body[@name="palm"]')
    palm.set('name', 'inspire_palm')
    for body in palm.iter('body'):
        body.set('gravcomp', '1')
    flange.append(palm)
    for element in hand.iter():
        if element.get('class') in ('visual', 'collision'):
            element.set('class', 'inspire_' + element.get('class'))
    for default in hand.find('default'):
        robot.find('default').append(default)
    for asset in hand.find('asset'):
        if asset.get('name') in ('skybox', 'groundplane'):
            continue
        if 'file' in asset.attrib:
            asset.set('file', str(hand_path.parent / asset.get('file')))
        robot.find('asset').append(asset)
    for actuator in hand.find('actuator'):
        actuator.set('class', 'inspire_hand')
        actuators.append(actuator)


def _aligned_robot(path, kinematics, timestep_s, inspire_model_path=None):
    """Keep mesh frames while aligning each joint with the SDK FK."""
    robot = ET.parse(path.parent / 'piper.xml').getroot()
    robot.find('compiler').set('meshdir', str(path.parent / 'assets'))
    robot.find('option').set('timestep', str(timestep_s))
    # CAD mesh frames differ from the SDK frames by constant rotations about
    # each hinge axis. Preserve those rotations while matching SDK joint origins.
    gauge_angles = np.deg2rad([-90., -7.78, 100.78, 180., 180., 0.])
    world, parent_mesh = np.eye(4), np.eye(4)
    k = kinematics
    zero_frames = k.joint_frames_at_zero() if hasattr(k, "joint_frames_at_zero") else None
    for i in range(6):
        if zero_frames is not None:
            world = zero_frames[i]
        else:
            rx = np.eye(4); rx[:3,:3] = Rotation.from_euler('x', k.alpha[i]).as_matrix()
            tx = np.eye(4); tx[0,3] = k.a[i]
            rz = np.eye(4); rz[:3,:3] = Rotation.from_euler('z', k.theta_offset[i]).as_matrix()
            tz = np.eye(4); tz[2,3] = k.d[i]
            world = world @ rx @ tx @ rz @ tz
        gauge = np.eye(4); gauge[:3,:3] = Rotation.from_euler('z', gauge_angles[i]).as_matrix()
        mesh_world = world @ gauge
        local = np.linalg.inv(parent_mesh) @ mesh_world
        body = robot.find(f'.//body[@name="link{i+1}"]')
        joint = robot.find(f'.//joint[@name="joint{i+1}"]')
        if body is None or joint is None:
            raise ValueError('Piper model is missing expected arm bodies/joints')
        body.set('pos', ' '.join(map(str, local[:3,3])))
        quat = Rotation.from_matrix(local[:3,:3]).as_quat()[[3,0,1,2]]
        body.set('quat', ' '.join(map(str, quat)))
        joint.set('pos', '0 0 0')
        joint.set('axis', '0 0 1')
        joint.set('range', f'{k.joint_min[i]} {k.joint_max[i]}')
        parent_mesh = mesh_world
    if inspire_model_path is not None:
        _attach_inspire(robot, inspire_model_path)
    return robot


def _add_arm(scene, robot, side, y_m):
    """Give a second instance of the Piper MJCF its own names and mount."""
    prefix = f'{side}_'
    # MuJoCo normally infers a mesh name from its filename.
    for mesh in robot.findall('asset/mesh'):
        if 'name' not in mesh.attrib:
            mesh.set('name', Path(mesh.get('file')).stem)
    references = ('name', 'class', 'childclass', 'mesh', 'material', 'texture',
                  'joint', 'joint1', 'joint2', 'body1', 'body2')
    for element in robot.iter():
        for key in references:
            if key in element.attrib:
                element.set(key, prefix + element.get(key))
    robot.find('worldbody/body').set('pos', f'0 {y_m} 0')
    for tag in ('default', 'asset', 'worldbody', 'contact', 'equality', 'actuator'):
        child = robot.find(tag)
        if child is not None:
            section = scene.find(tag)
            if section is None:
                section = ET.SubElement(scene, tag)
            section.extend(child)


def _sdk_aligned_model(mujoco, path, kinematics, timestep_s, inspire_model_path=None,
                       base_spacing_m=None, *, left_inspire_model_path=None):
    path = Path(path).resolve()
    scene = ET.parse(path).getroot()
    include = scene.find('include')
    if include is None or include.get('file') != 'piper.xml':
        raise ValueError('Expected Menagerie Piper scene.xml including piper.xml')
    right = _aligned_robot(path, kinematics, timestep_s, inspire_model_path)
    if base_spacing_m is None:
        return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'),
                                             assets={'piper.xml': ET.tostring(right)})

    scene.remove(include)
    scene.append(right.find('compiler'))
    scene.append(right.find('option'))
    left = _aligned_robot(path, kinematics, timestep_s, left_inspire_model_path)
    _add_arm(scene, left, 'left', base_spacing_m / 2)
    _add_arm(scene, right, 'right', -base_spacing_m / 2)
    camera = scene.find('worldbody/camera[@name="scene"]')
    if camera is not None:
        camera.set('pos', '-0.62 0 0.95')
        camera.set('xyaxes', '0 -1 0 0.632 0 0.775')
    return mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding='unicode'))


class PiperMujocoScene:
    """Own one MuJoCo world, physics thread and viewer for all simulated arms."""

    def __init__(self, model_path, viewer=True, timestep_s=.002, inspire_model_path=None,
                 base_spacing_m=None, *, left_inspire_model_path=None, kinematics=None):
        if not np.isfinite(timestep_s) or not 0 < timestep_s <= .01:
            raise ValueError('Simulation timestep must be in (0, .01] seconds')
        if base_spacing_m is not None and (not np.isfinite(base_spacing_m) or base_spacing_m <= 0):
            raise ValueError('Base spacing must be finite and positive')
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError("MuJoCo simulation requires: pip install 'mujoco>=3.2,<4'") from exc
        self.mujoco = mujoco
        self.model = _sdk_aligned_model(mujoco, model_path, kinematics or PiperKinematics(), timestep_s,
                                        inspire_model_path, base_spacing_m,
                                        left_inspire_model_path=left_inspire_model_path)
        self.data = mujoco.MjData(self.model)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = None
        self._physics_error = None
        self._last_step = None
        self._want_viewer = viewer
        self.viewer = None
        self._view_model = self._view_data = None
        self._last_sync = 0.
        self._connected = False

    @property
    def physics_running(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_running(self):
        return self.physics_running and (self.viewer is None or self.viewer.is_running())

    def connect(self):
        if self._connected:
            return
        try:
            self.mujoco.mj_forward(self.model, self.data)
            if self._want_viewer:
                from mujoco import viewer
                # A separate rendering snapshot avoids blocking physics during
                # slow window creation, redraws or driver synchronization.
                self._view_model = copy.copy(self.model)
                self._view_data = self.mujoco.MjData(self._view_model)
                self.mujoco.mj_copyData(self._view_data,self.model,self.data)
                self.viewer = viewer.launch_passive(self._view_model,self._view_data)
            self._last_step = time.monotonic()
            self._stop.clear()
            self._thread = threading.Thread(target=self._physics_loop, name='piper-mujoco', daemon=True)
            self._connected = True
            self._thread.start()
        except BaseException:
            self.close()
            raise

    def _physics_loop(self):
        deadline = time.monotonic()
        try:
            while not self._stop.is_set():
                with self._lock:
                    self.mujoco.mj_step(self.model,self.data)
                    self._last_step = time.monotonic()
                    if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                        raise RuntimeError('Non-finite MuJoCo state')
                deadline += self.model.opt.timestep
                now = time.monotonic()
                if deadline < now - .1:
                    deadline = now  # avoid an unbounded catch-up burst
                self._stop.wait(max(0., deadline-now))
        except BaseException as exc:
            self._physics_error = exc
            self._stop.set()

    def sync(self):
        if self._physics_error is not None:
            raise RuntimeError(f'MuJoCo physics failed: {self._physics_error}')
        if self.viewer is not None and time.monotonic()-self._last_sync >= 1/60:
            with self._lock:
                self.mujoco.mj_copyData(self._view_data,self.model,self.data)
            self.viewer.sync()
            self._last_sync = time.monotonic()

    def capture_camera_state(self, state, state_spec):
        with self._lock:
            self.mujoco.mj_getState(self.model, self.data, state, state_spec)
            return time.monotonic_ns(), self.data.time

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.)
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self._connected = False


class PiperMujocoBackend(PiperBackend):
    """Piper joint and hand I/O for one arm in a MuJoCo scene."""

    def __init__(self, model_path=None, viewer=True, timestep_s=.002,
                 inspire_model_path=None, *, scene=None, prefix='', **kwargs):
        kwargs.pop('dry_run', None)
        super().__init__(dry_run=True, **kwargs)
        self._owns_scene = scene is None
        self.scene = scene or PiperMujocoScene(model_path, viewer, timestep_s, inspire_model_path,
                                               kinematics=self.kinematics)
        self.model = self.scene.model
        self.data = self.scene.data
        self.prefix = prefix
        self.arm_joints = np.array([self.model.joint(f'{prefix}joint{i}').id for i in range(1, 7)])
        self.arm_qpos = self.model.jnt_qposadr[self.arm_joints].copy()
        self.arm_actuators = np.array([self.model.actuator(f'{prefix}joint{i}').id for i in range(1, 7)])
        self.gripper_actuator = None
        if inspire_model_path is None:
            self.gripper_actuator = self.model.actuator(f'{prefix}gripper').id
            self.finger_qpos = np.array([
                self.model.jnt_qposadr[self.model.joint(f'{prefix}joint{i}').id] for i in (7, 8)
            ])
        self.flange_body = self.model.body(f'{prefix}link6').id
        if self._q.shape != (6,) or not np.isfinite(self._q).all():
            raise ValueError('Invalid initial simulation joints')
        super().send_arm(self._q)
        self.data.qpos[self.arm_qpos] = self._q
        self.data.ctrl[self.arm_actuators] = self._q
        self.scene.mujoco.mj_forward(self.model, self.data)

    def connect(self):
        self.scene.connect()

    def get_joint_position(self):
        with self.scene._lock:
            if (not self.scene.physics_running
                    or time.monotonic() - self.scene._last_step > self.feedback_timeout):
                return None
            return self.data.qpos[self.arm_qpos].copy()

    def enable(self):
        if self.get_joint_position() is None:
            raise RuntimeError('No fresh MuJoCo joint feedback')
        self._enabled = True

    def send_arm(self,q):
        if not self._enabled:
            raise RuntimeError('MuJoCo arm is not enabled')
        # Reuse the real backend's shape, finiteness, limits and units validation.
        super().send_arm(q)
        with self.scene._lock:
            self.data.ctrl[self.arm_actuators] = self._q

    def send_inspire(self, actuator_ids, values):
        if self.gripper_actuator is not None or not self._enabled:
            raise RuntimeError('Inspire simulation actuators are unavailable')
        bounds = self.model.actuator_ctrlrange[actuator_ids]
        with self.scene._lock:
            self.data.ctrl[actuator_ids] = np.clip(values, bounds[:, 0], bounds[:, 1])

    def send_gripper(self,width_m):
        if self.gripper_actuator is None:
            raise RuntimeError('Native gripper is not mounted')
        if not self._enabled:
            raise RuntimeError('MuJoCo arm is not enabled')
        super().send_gripper(width_m)
        with self.scene._lock:
            self.data.ctrl[self.gripper_actuator] = width_m/2

    def get_gripper_width(self):
        with self.scene._lock:
            return float(self.data.qpos[self.finger_qpos[0]] - self.data.qpos[self.finger_qpos[1]])

    def hold(self):
        if self._enabled:
            # Local in-process state remains available even after a wall-clock
            # feedback timeout (e.g. a long render). No remote read is necessary.
            with self.scene._lock:
                q = self.data.qpos[self.arm_qpos].copy()
            self.send_arm(np.clip(q, self.kinematics.joint_min, self.kinematics.joint_max))

    def close(self):
        try:
            if self._enabled and self.scene.physics_running:
                self.hold()
        finally:
            self._enabled = False
            if self._owns_scene:
                self.scene.close()
