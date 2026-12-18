"""Nonblocking RH56DFX angle polling on the same serial owner as command output."""
import struct
import time


class Rh56Feedback:
    def __init__(self, serial, hand_id):
        self.serial = serial
        self.header = bytes((0x90, 0xEB, hand_id, 15, 0x11, 0x0A, 0x06))
        request = bytes((0xEB, 0x90, hand_id, 4, 0x11, 0x0A, 0x06, 12))
        self.request = request + bytes((sum(request[2:]) & 255,))
        self.pending = None
        self.received = None
        self.next_poll = 0.
        self.buffer = b''

    def poll(self, now=None):
        now = time.monotonic() if now is None else now
        waiting = min(self.serial.in_waiting, 256)
        if waiting:
            self.buffer += self.serial.read(waiting)
        # Search by the complete response header, ignoring angle-write ACKs.
        offset = self.buffer.find(self.header)
        while offset >= 0 and len(self.buffer) - offset >= 20:
            packet = self.buffer[offset:offset + 20]
            self.buffer = self.buffer[offset + 20:]
            if (self.pending is not None and now - self.pending <= .12
                    and sum(packet[2:-1]) & 255 == packet[-1]):
                values = struct.unpack('<6h', packet[7:-1])
                if all(0 <= value <= 1000 for value in values):
                    self.received = (self.pending, values)
                self.pending = None
            offset = self.buffer.find(self.header)
        self.buffer = self.buffer[-19:]
        if self.pending is not None and now - self.pending > .12:
            self.pending = None
            self.buffer = b''
        if self.pending is None and now >= self.next_poll:
            self.next_poll = now + .05
            if self.serial.write(self.request) == len(self.request):
                self.pending = now
        if self.received and now - self.received[0] <= .15:
            return self.received
        return None
