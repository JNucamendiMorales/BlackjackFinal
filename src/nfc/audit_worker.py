"""Registro NFC asincrono e independiente del motor Blackjack."""

from dataclasses import dataclass
from threading import Thread, Event, Lock
from time import monotonic

from src.nfc.reader import NFCAuditReader


@dataclass(frozen=True)
class NFCRecord:

    sequence: int
    timestamp: float
    uid: str
    card: str


class NFCAuditWorker:

    def __init__(self, reader_factory=NFCAuditReader):

        self.reader_factory = reader_factory

        self.stop_event = Event()
        self.ready = Event()
        self.lock = Lock()

        self.thread = None
        self.records = []

        self.last_uid = None
        self.absent_since = None

        self.duplicates = 0
        self.invalid_reads = 0
        self.error = None

    def start(self):

        if self.thread is not None:
            return False

        self.thread = Thread(
            target=self._run,
            daemon=True,
            name="BlackjackNFCAudit"
        )

        self.thread.start()

        return True

    def _register(self, uid, card):

        now = monotonic()

        with self.lock:

            self.absent_since = None

            if uid == self.last_uid:

                self.duplicates += 1
                return False

            self.records.append(
                NFCRecord(
                    sequence=len(self.records) + 1,
                    timestamp=now,
                    uid=uid,
                    card=card
                )
            )

            self.last_uid = uid

            return True

    def _absent(self):

        now = monotonic()

        with self.lock:

            if self.absent_since is None:
                self.absent_since = now

            elif now - self.absent_since >= 0.15:
                self.last_uid = None

    def _run(self):

        try:

            from smartcard.Exceptions import (
                NoCardException
            )

            reader = self.reader_factory()

            self.ready.set()

            while not self.stop_event.is_set():

                try:

                    uid, card = reader.read_tag()

                    if not self.stop_event.is_set():
                        self._register(uid, card)

                except NoCardException:

                    self._absent()

                except ValueError:

                    with self.lock:
                        self.invalid_reads += 1
                        self.absent_since = None

                except Exception as exc:

                    with self.lock:
                        self.error = type(exc).__name__
                        self.absent_since = None

                    self.stop_event.wait(0.30)

                self.stop_event.wait(0.08)

        except Exception as exc:

            with self.lock:
                self.error = type(exc).__name__

        finally:

            self.ready.clear()

    def snapshot(self):

        with self.lock:
            return tuple(self.records)

    def statistics(self):

        with self.lock:

            return {
                "registered": len(self.records),
                "duplicates_suppressed": self.duplicates,
                "invalid_reads": self.invalid_reads,
                "error": self.error
            }

    def close(self):

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join(timeout=1.0)

        return (
            self.thread is None
            or not self.thread.is_alive()
        )
