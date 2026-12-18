"""Capture measured feedback and successful commands from the existing hardware owners."""
import math
import time

from avp_robot_teleop.hardware.rh56_feedback import Rh56Feedback


class RealCapture:
    def __init__(self, controllers, output_types):
        self.channels = []
        self.names = []
        for side, controller in controllers.items():
            hand = controller.hand_output
            feedback = None
            names = ['q%d' % i for i in range(1, 7)]
            if output_types[side] == 'piper_gripper':
                names.append('gripper_opening_m')
            else:
                names.extend(name + '_raw' for name in controller.names)
                feedback = Rh56Feedback(hand.ser, hand.hand_id)
            self.names.extend(side + '_' + name for name in names)
            self.channels.append((controller, feedback))
        self.side = next(iter(controllers)) if len(controllers) == 1 else None

    def sample(self):
        state, action, observed, commanded = [], [], [], []
        issue = ''
        for controller, feedback in self.channels:
            if controller.state != 'following' or controller.last_sequence is None:
                issue = 'waiting for active arm and hand commands'
                continue
            bus, hand = controller.bus, controller.hand_output
            try:
                q = bus.get_joint_position()
                hand_sample = bus.get_gripper_feedback() if feedback is None else feedback.poll()
            except (OSError, RuntimeError, ValueError, AttributeError) as exc:
                issue = str(exc) or 'feedback read failed'
                continue
            if q is None or hand_sample is None:
                issue = 'arm or hand feedback missing or stale'
                continue
            arm_t = bus._feedback_changed
            hand_t, value = hand_sample
            if feedback is None:
                targets = [round(bus.gripper_width_m * 1e6) / 1e6]
                values = [value]
            else:
                channel_order = [hand.CHANNEL_ORDER.index(hand.JOINT_NAME_TO_CHANNEL[name])
                                 for name in controller.names]
                targets = [hand.last_capture_command[index] for index in channel_order]
                values = [value[index] for index in channel_order]
            state.extend([*q, *values])
            action.extend([*bus.last_arm_command_rad, *targets])
            observed.extend((arm_t, hand_t))
            commanded.append(controller.last_time)
        valid = not issue and all(math.isfinite(value) for value in state + action)
        row = {'t': time.monotonic(), 'joint_names': self.names, 'arm_side': self.side,
               'following': valid, 'issue': issue}
        if valid:
            row.update(state=state, action=action, observation_times=observed, action_times=commanded)
        return row
