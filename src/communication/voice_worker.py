"""Escucha asincrona y contextual de comandos de voz."""

import subprocess
from threading import Thread, Event, Lock
from time import monotonic

import numpy as np

from src.communication.voice_recognizer import VoiceRecognizer
from src.communication.voice_commands import COMMANDS


class VoiceWorker:

    def __init__(self, references, device):

        self.recognizer = VoiceRecognizer(references)
        self.device = device

        self.stop_event = Event()
        self.lock = Lock()

        self.context = None
        self.allowed = ()
        self.generation = 0
        self.pending = None
        self.thread = None

    def start(self):

        if self.thread is not None:
            return

        self.thread = Thread(
            target=self._run,
            daemon=True,
            name="BlackjackVoice"
        )

        self.thread.start()

    def set_context(self, context, allowed):

        allowed = tuple(allowed)

        with self.lock:

            if (
                context != self.context
                or allowed != self.allowed
            ):
                self.context = context
                self.allowed = allowed
                self.generation += 1
                self.pending = None

    def poll(self, context):

        with self.lock:

            result = self.pending
            self.pending = None

            if result is None:
                return None

            generation, word, captured_at = result

            if generation != self.generation:
                return None

            if context != self.context:
                return None

            if word not in self.allowed:
                return None

            if monotonic() - captured_at > 1.0:
                return None

            return COMMANDS.get(word)

    def _capture(self):

        result = subprocess.run([
            "arecord",
            "-q",
            "-D", self.device,
            "-f", "S16_LE",
            "-r", "16000",
            "-c", "1",
            "-d", "2",
            "-t", "raw"
        ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5,
            check=True
        )

        return np.frombuffer(
            result.stdout,
            dtype="<i2"
        ).astype(np.float32) / 32768.0

    def _run(self):

        while not self.stop_event.is_set():

            with self.lock:
                generation = self.generation
                allowed = self.allowed
                pending = self.pending

            if not allowed or pending is not None:
                self.stop_event.wait(0.05)
                continue

            try:

                samples = self._capture()
                captured_at = monotonic()

                word, scores = self.recognizer.recognize(
                    samples,
                    allowed
                )

                if word is None:
                    continue

                with self.lock:

                    if generation != self.generation:
                        continue

                    if self.stop_event.is_set():
                        break

                    self.pending = (
                        generation,
                        word,
                        captured_at
                    )

                print("[VOZ] Reconocido:", word)

            except Exception as exc:

                print("[VOZ] Captura no disponible:", exc)
                self.stop_event.wait(1)

    def close(self):

        self.stop_event.set()
        self.set_context(None, ())

        if self.thread is not None:
            self.thread.join(timeout=0.2)
