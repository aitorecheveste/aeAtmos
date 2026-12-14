"""Drive the Nuke progress task on the GUI thread while the solver runs."""

import os
import re
import signal
import time

import nuke


FRAME = re.compile(r"\bframe\s+(-?\d+)\s+\((\d+)/(\d+)\)")
DEVICE = re.compile(r"\bdevice\s+(\w+)")


class SimulationProgress:
    def __init__(self, title, status):
        try:
            from PySide6.QtCore import QTimer
        except ImportError:
            from PySide2.QtCore import QTimer

        self.task = nuke.ProgressTask(title)
        self.timer = QTimer()
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.poll)
        self.status = status
        self.device = ""
        self.remainder = b""
        self.cancelled_at = None
        self.update(0, "Preparing scene…")

    def update(self, progress, message):
        self.status(message)
        self.task.setMessage(message)
        self.task.setProgress(progress)

    def preparing(self, message):
        self.update(0, message)

    def attach(self, process, log_path, finish):
        self.process = process
        self.log = log_path.open("rb")
        self.finish = finish
        self.timer.start()

    def poll(self):
        code = self.process.poll()
        if code is not None:
            self.timer.stop()
            self.log.close()
            try:
                self.finish(code, self.cancelled_at is not None)
            finally:
                self.close()
            return

        if self.cancelled_at is not None:
            if time.monotonic() - self.cancelled_at > 2:
                self.stop_process(force=True)
            return
        if self.task.isCancelled():
            self.cancelled_at = time.monotonic()
            self.stop_process()
            self.status("Cancelling simulation…")
            return

        data = self.remainder + self.log.read()
        *lines, self.remainder = data.split(b"\n")
        latest = None
        device_seen = False
        for raw_line in lines:
            line = raw_line.decode("utf-8", errors="replace")
            frame = FRAME.search(line)
            if frame:
                latest = frame
            elif ": grid " in line:
                device = DEVICE.search(line)
                if device:
                    self.device = device[1].upper()
                    device_seen = True
        if latest:
            frame, done, total = map(int, latest.groups())
            device = f" · {self.device}" if self.device else ""
            if done >= total:
                self.update(99, f"Finishing cache · {done}/{total}{device}")
            else:
                self.update(min(98, 100 * done // total), f"Simulating frame {frame} · {done}/{total}{device}")
        elif device_seen:
            self.update(0, f"Simulating first frame · {self.device}")

    def stop_process(self, force=False):
        try:
            if os.name == "posix":
                os.killpg(self.process.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                self.process.kill()
            else:
                self.process.terminate()
        except ProcessLookupError:
            pass

    def close(self):
        self.timer.stop()
        self.timer.timeout.disconnect()
        self.timer.deleteLater()
        self.task = None
