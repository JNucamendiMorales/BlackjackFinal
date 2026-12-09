"""Coordinacion asincrona de voz y anuncios mediante ESP32."""

from collections import deque
from threading import Thread, Event, Lock
from time import monotonic

from src.communication.esp32_transport import ESP32Transport
from src.communication.voice_recognizer import VoiceRecognizer
from src.communication.voice_commands import COMMANDS


class AudioCoordinator:

    def __init__(self, port, references, transport=None):

        self.transport = (
            transport
            if transport is not None
            else ESP32Transport(port)
        )

        self.recognizer = VoiceRecognizer(references)

        self.lock = Lock()

        self.stop_event = Event()
        self.ready = Event()

        self.thread = None

        self.messages = deque(maxlen=8)

        self.context = None
        self.allowed = ()

        self.generation = 0
        self.pending = None

        self.busy = False
        self.speaking = False

        self.spoken = 0
        self.captures = 0
        self.recognized = 0
        self.discarded = 0

        self.error = None

    def start(self):

        if self.thread is not None:
            return False

        self.thread = Thread(
            target=self._run,
            daemon=True,
            name="BlackjackAudioCoordinator"
        )

        self.thread.start()

        return True

    def announce(self, line1, line2=""):

        with self.lock:

            if self.stop_event.is_set():
                return False

            # Invalidar cualquier captura anterior.

            self.generation += 1
            self.pending = None

            # Conservar exclusivamente el anuncio mas reciente.

            self.messages.clear()

            self.messages.append(
                (str(line1), str(line2))
            )

            return True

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

            if (
                not self.ready.is_set()
                or self.speaking
                or self.messages
            ):

                return None

            result = self.pending
            self.pending = None

            if result is None:
                return None

            generation, word, captured_at = result

            if (
                generation != self.generation
                or context != self.context
                or word not in self.allowed
                or monotonic() - captured_at > 1.0
            ):

                self.discarded += 1
                return None

            return COMMANDS.get(word)

    def _run(self):

        try:

            if not self.transport.connect():

                self.error = (
                    self.transport.error
                    or "Conexion ESP32 no disponible"
                )

                return

            self.ready.set()

            while not self.stop_event.is_set():

                message = None
                capture = False

                with self.lock:

                    if self.messages:

                        message = self.messages.popleft()

                        self.speaking = True
                        self.busy = True

                        self.pending = None

                    elif (
                        self.allowed
                        and self.context is not None
                        and self.pending is None
                    ):

                        generation = self.generation
                        allowed = self.allowed

                        self.busy = True

                        capture = True

                if message is not None:

                    # No iniciar captura hasta recibir AUDIO_FIN.

                    success = self.transport.speak(
                        *message
                    )

                    with self.lock:

                        self.speaking = False
                        self.busy = False

                        self.pending = None

                        if success:
                            self.spoken += 1

                    if not success:

                        self.error = (
                            self.transport.error
                            or "Reproduccion no confirmada"
                        )

                        break

                    # Margen adicional para eco residual.

                    self.stop_event.wait(0.30)

                    continue

                if capture:

                    samples = self.transport.capture()

                    captured_at = monotonic()

                    with self.lock:

                        self.busy = False

                        if samples is not None:
                            self.captures += 1

                    if samples is None:

                        self.error = (
                            self.transport.error
                            or "Captura ESP32 no disponible"
                        )

                        break

                    with self.lock:

                        obsolete = (
                            generation != self.generation
                            or bool(self.messages)
                            or self.stop_event.is_set()
                        )

                        if obsolete:
                            self.discarded += 1

                    if obsolete:
                        continue

                    word, scores = (
                        self.recognizer.recognize(
                            samples,
                            allowed
                        )
                    )

                    if word is None:
                        continue

                    with self.lock:

                        if (
                            generation != self.generation
                            or word not in self.allowed
                            or self.messages
                            or self.stop_event.is_set()
                        ):

                            self.discarded += 1
                            continue

                        self.pending = (
                            generation,
                            word,
                            captured_at
                        )

                        self.recognized += 1

                    continue

                self.stop_event.wait(0.05)

        except Exception as exc:

            self.error = (
                type(exc).__name__
                + ": "
                + str(exc)
            )

        finally:

            self.ready.clear()

            with self.lock:

                self.busy = False
                self.speaking = False
                self.pending = None

            self.transport.close()

    def statistics(self):

        with self.lock:

            return {
                "announcements": self.spoken,
                "captures": self.captures,
                "recognized": self.recognized,
                "discarded": self.discarded,
                "error": self.error
            }

    def close(self):

        self.stop_event.set()

        self.set_context(None, ())

        with self.lock:

            self.messages.clear()

        if self.thread is not None:

            self.thread.join(timeout=0.20)

        return (
            self.thread is None
            or not self.thread.is_alive()
        )
