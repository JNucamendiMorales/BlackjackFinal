"""Salida de audio independiente del ciclo de vision."""

from queue import Queue, Empty, Full
from threading import Thread, Event
from src.communication.esp32_audio import ESP32Audio


class AudioWorker:

    def __init__(self, port, transport=None):
        self.port = port
        self.audio = transport if transport is not None else ESP32Audio()
        self.messages = Queue(maxsize=8)
        self.stop_event = Event()
        self.ready = Event()
        self.thread = None

    def start(self):
        if self.thread is not None:
            return False

        self.thread = Thread(
            target=self._run,
            daemon=True,
            name="BlackjackAudio"
        )
        self.thread.start()
        return True

    def announce(self, line1, line2=""):
        if not self.ready.is_set():
            return False

        if self.stop_event.is_set():
            return False

        try:
            self.messages.put_nowait((line1, line2))
            return True
        except Full:
            return False

    def _run(self):
        try:
            if not self.audio.connect(self.port):
                return

            self.ready.set()

            while not self.stop_event.is_set():
                try:
                    message = self.messages.get(timeout=0.2)
                except Empty:
                    continue

                try:
                    if not self.audio.speak(*message):
                        break

                    self.stop_event.wait(2.0)

                finally:
                    self.messages.task_done()

        except Exception as exc:
            print("[AUDIO] Error:", type(exc).__name__)

        finally:
            self.ready.clear()
            self.audio.close()

    def close(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=0.2)
