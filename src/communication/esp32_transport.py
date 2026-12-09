"""Transporte serial coordinado para ESP32 Blackjack Audio V2."""

import base64
import time

from threading import Lock
from itertools import count

import numpy as np
import serial

from src.communication.esp32_audio import normalize


class ESP32Transport:

    def __init__(self, port):

        self.port = port
        self.connection = None
        self.lock = Lock()
        self.requests = count(1)
        self.connected = False
        self.error = None

    def _send(self, message):

        data = (message + "\n").encode("utf-8")

        self.connection.write(data)
        self.connection.flush()

    def _read(self):

        return self.connection.readline().decode(
            "utf-8",
            errors="ignore"
        ).strip()

    def _wait_for(self, expected, timeout):

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            response = self._read()

            if response == expected:
                return True

        return False

    def connect(self, timeout=8.0):

        with self.lock:

            self._close_unlocked()

            try:

                self.connection = serial.Serial(
                    self.port,
                    baudrate=115200,
                    timeout=0.25,
                    write_timeout=2.0
                )

                time.sleep(2.0)

                self.connection.reset_input_buffer()

                deadline = time.monotonic() + timeout
                ready = False

                while time.monotonic() < deadline:

                    self._send("HOLA")

                    if self._wait_for("LISTO", 1.0):
                        ready = True
                        break

                if not ready:
                    raise RuntimeError("ESP32 sin respuesta")

                self._send("CAPACIDADES")

                if not self._wait_for(
                    "BLACKJACK_AUDIO_V2|16000|16|MONO",
                    3.0
                ):
                    raise RuntimeError(
                        "Firmware extendido no disponible"
                    )

                self.connected = True
                self.error = None

                return True

            except Exception as exc:

                self.error = str(exc)
                self._close_unlocked()

                return False

    def speak(self, line1, line2="", timeout=30.0):

        with self.lock:

            if not self.connected:
                return False

            request = str(next(self.requests))

            message = (
                "AUDIO|" + request + "|"
                + normalize(line1) + "|"
                + normalize(line2)
            )

            try:

                self._send(message)

                deadline = time.monotonic() + timeout

                while time.monotonic() < deadline:

                    response = self._read()

                    if response == "AUDIO_FIN|" + request:
                        return True

                    if response == "AUDIO_ERROR|" + request:
                        raise RuntimeError(
                            "Error de reproduccion ESP32"
                        )

                raise TimeoutError(
                    "ESP32 no confirmo fin de audio"
                )

            except Exception as exc:

                self.error = str(exc)
                self._close_unlocked()

                return False

    def capture(self, timeout=25.0):

        with self.lock:

            if not self.connected:
                return None

            request = str(next(self.requests))

            try:

                self._send("CAPTURAR|" + request)

                deadline = time.monotonic() + timeout

                expected_bytes = None
                buffer = bytearray()

                while time.monotonic() < deadline:

                    response = self._read()

                    if response == "MIC_ERROR|" + request:

                        raise RuntimeError(
                            "Error de captura INMP441"
                        )

                    if response.startswith(
                        "MIC_INICIO|" + request + "|"
                    ):

                        parts = response.split("|")

                        if len(parts) != 5:
                            raise ValueError(
                                "Cabecera MIC invalida"
                            )

                        if expected_bytes is not None:
                            raise ValueError(
                                "Cabecera MIC repetida"
                            )

                        rate = int(parts[2])

                        expected_bytes = int(parts[3])

                        if rate != 16000:
                            raise ValueError(
                                "Frecuencia incorrecta"
                            )

                        if expected_bytes != 64000:
                            raise ValueError(
                                "Longitud de captura incorrecta"
                            )

                    elif response.startswith(
                        "MIC_DATOS|" + request + "|"
                    ):

                        if expected_bytes is None:
                            raise ValueError(
                                "Datos sin cabecera MIC"
                            )

                        parts = response.split("|", 3)

                        if len(parts) != 4:
                            raise ValueError(
                                "Bloque MIC invalido"
                            )

                        offset = int(parts[2])

                        if offset != len(buffer):
                            raise ValueError(
                                "Bloque fuera de secuencia"
                            )

                        decoded = base64.b64decode(
                            parts[3],
                            validate=True
                        )

                        buffer.extend(decoded)

                        if len(buffer) > expected_bytes:
                            raise ValueError(
                                "Exceso de datos MIC"
                            )

                    elif response == "MIC_FIN|" + request:

                        if (
                            expected_bytes is None
                            or len(buffer) != expected_bytes
                        ):
                            raise ValueError(
                                "Captura MIC incompleta"
                            )

                        samples = np.frombuffer(
                            bytes(buffer),
                            dtype="<i2"
                        ).astype(np.float32)

                        samples /= 32768.0

                        return samples

                raise TimeoutError(
                    "Tiempo de captura agotado"
                )

            except Exception as exc:

                self.error = str(exc)
                self._close_unlocked()

                return None

    def _close_unlocked(self):

        self.connected = False

        if self.connection is not None:

            try:
                self.connection.close()
            except Exception:
                pass

        self.connection = None

    def close(self):

        with self.lock:
            self._close_unlocked()
