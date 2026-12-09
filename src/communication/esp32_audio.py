"""Comunicacion independiente con ESP32."""
import time
import unicodedata
import serial
from serial.tools import list_ports


def available_ports():
    return list(list_ports.comports())


def normalize(text):
    text = unicodedata.normalize("NFKD", str(text))
    text = text.encode("ascii", "ignore").decode()
    return " ".join(text.replace("|", " ").split())


class ESP32Audio:

    def __init__(self):
        self.connection = None
        self.connected = False

    def connect(self, port, timeout=8):
        self.close()

        try:
            self.connection = serial.Serial(
                port,
                baudrate=115200,
                timeout=0.2,
                write_timeout=1
            )

            time.sleep(2)
            self.connection.reset_input_buffer()

            deadline = time.monotonic() + timeout
            next_hello = 0

            while time.monotonic() < deadline:
                now = time.monotonic()

                if now >= next_hello:
                    self.connection.write(b"HOLA\n")
                    next_hello = now + 1

                response = self.connection.readline()
                response = response.decode(
                    "utf-8", errors="ignore"
                ).strip()

                if response == "LISTO":
                    self.connected = True
                    return True

        except (serial.SerialException, OSError):
            pass

        self.close()
        return False

    def speak(self, line1, line2=""):
        if not self.connected:
            return False

        message = (
            normalize(line1) + "|" +
            normalize(line2) + "\n"
        )

        try:
            self.connection.write(message.encode("utf-8"))
            return True

        except (serial.SerialException, OSError):
            self.close()
            return False

    def close(self):
        self.connected = False

        if self.connection is not None:
            try:
                self.connection.close()
            except (serial.SerialException, OSError):
                pass

        self.connection = None
