"""Optional line-based control for a supervising process."""
import json
import os
from queue import Empty, Full, Queue
import sys
from threading import Event, Thread


class PipeControl:
    def __init__(self):
        self.stopping = Event()
        self.commands = Queue(maxsize=8)
        Thread(target=self._read, name='avp-control-pipe', daemon=True).start()

    def _read(self):
        pending = b''
        try:
            while True:
                chunk = os.read(sys.stdin.fileno(), 1024)
                if not chunk:
                    return
                *lines, pending = (pending + chunk).split(b'\n')
                if len(pending) >= 1024:
                    return
                for line in lines:
                    command = line.strip()
                    if command == b'q':
                        return
                    if command in (b's', b'p'):
                        self.commands.put_nowait(command.decode('ascii'))
        except (OSError, Full):
            pass
        finally:
            self.stopping.set()

    def poll(self):
        if self.stopping.is_set():
            return 'q'
        try:
            return self.commands.get_nowait()
        except Empty:
            return None

    @staticmethod
    def report(event, **fields):
        print('AVP_EVENT ' + json.dumps({'event': event, **fields}), flush=True)
