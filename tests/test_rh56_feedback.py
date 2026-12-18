import struct
import unittest

from avp_robot_teleop.hardware.rh56_feedback import Rh56Feedback


class Serial:
    def __init__(self):
        self.rx = b''
        self.tx = []

    @property
    def in_waiting(self):
        return len(self.rx)

    def read(self, size):
        part, self.rx = self.rx[:size], self.rx[size:]
        return part

    def write(self, packet):
        self.tx.append(packet)
        return len(packet)


class Rh56Test(unittest.TestCase):
    def test_fragmented_feedback_ignores_write_ack_and_expires(self):
        port = Serial()
        reader = Rh56Feedback(port, 1)
        self.assertIsNone(reader.poll(1.0))
        self.assertEqual(port.tx, [bytes.fromhex('eb 90 01 04 11 0a 06 0c 32')])
        packet = reader.header + struct.pack('<6h', 0, 10, 50, 100, 200, 1000)
        packet += bytes((sum(packet[2:]) & 255,))
        port.rx = bytes.fromhex('90 eb 01 04 12 ce 05 01 eb') + packet[:8]
        self.assertIsNone(reader.poll(1.02))
        port.rx = packet[8:]
        self.assertEqual(reader.poll(1.04), (1.0, (0, 10, 50, 100, 200, 1000)))
        self.assertIsNone(reader.poll(1.16))

    def test_corrupt_packet_is_not_feedback(self):
        port = Serial()
        reader = Rh56Feedback(port, 2)
        reader.poll(1.)
        port.rx = reader.header + bytes(13)
        self.assertIsNone(reader.poll(1.02))
