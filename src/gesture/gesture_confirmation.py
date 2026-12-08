from dataclasses import dataclass
from enum import Enum
import math

from src.gesture.gesture_detector import Gesture

from src.gesture.temporal_gesture_tracker import (
    TemporalGestureTracker,
    GestureState,
)


class ConfirmationState(str, Enum):

    INACTIVE = "INACTIVE"
    WAIT_CLEAR = "WAIT_CLEAR"
    WAITING = "WAITING"
    TRACKING = "TRACKING"
    WAIT_RELEASE = "WAIT_RELEASE"
    VERIFY_RELEASE = "VERIFY_RELEASE"
    CONFIRMED = "CONFIRMED"
    LOCKED = "LOCKED"


@dataclass(frozen=True, slots=True)
class GestureDecision:

    decision_id: int

    player: str

    gesture: Gesture

    validated_at: float

    confirmed_at: float

    frame_id: int


@dataclass(frozen=True, slots=True)
class ConfirmationResult:

    state: ConfirmationState

    player: str | None

    observed: Gesture

    candidate: Gesture | None

    gesture_elapsed: float

    gesture_progress: float

    release_elapsed: float

    release_progress: float

    newly_confirmed: bool

    decision: GestureDecision | None

    reason: str


class GestureConfirmation:

    def __init__(self, release_seconds=0.5):

        if (
            not math.isfinite(release_seconds)
            or release_seconds <= 0
        ):

            raise ValueError("Tiempo de retirada invalido.")

        self.release_seconds = float(release_seconds)

        self.tracker = TemporalGestureTracker()

        self.sequence = 0

        self.deactivate()

    def deactivate(self):

        self.tracker.deactivate()

        self.player = None

        self.state = ConfirmationState.INACTIVE

        self.candidate = None

        self.validated_at = None

        self.release_started_at = None

        self.release_elapsed = 0.0

        self.gesture_elapsed = 0.0

        self.gesture_progress = 0.0

        self.decision = None

    def activate(self, player):

        # Activar solamente cuando el juego autorice
        # una nueva decision del jugador.

        if player not in self.tracker.VALID_PLAYERS:

            raise ValueError("Jugador invalido.")

        self.deactivate()

        self.tracker.activate(player)

        self.player = player

        self.state = ConfirmationState.WAIT_CLEAR

    def cancel_pending(self):

        player = self.player

        if player is None:

            self.deactivate()

        else:

            self.activate(player)

    def make_result(
        self,
        observed,
        reason,
        newly_confirmed=False
    ):

        return ConfirmationResult(
            state=self.state,
            player=self.player,
            observed=observed,
            candidate=self.candidate,
            gesture_elapsed=self.gesture_elapsed,
            gesture_progress=self.gesture_progress,
            release_elapsed=self.release_elapsed,
            release_progress=min(
                1.0,
                self.release_elapsed
                / self.release_seconds
            ),
            newly_confirmed=newly_confirmed,
            decision=(
                self.decision
                if newly_confirmed
                else None
            ),
            reason=reason
        )

    def observe(
        self,
        player,
        gesture,
        timestamp,
        frame_id
    ):

        if not isinstance(gesture, Gesture):

            raise ValueError("Gesto invalido.")

        if self.state == ConfirmationState.INACTIVE:

            return self.make_result(
                gesture,
                "Reconocimiento deshabilitado"
            )

        if player != self.player:

            return self.make_result(
                gesture,
                "Jugador no autorizado"
            )

        if self.state in (
            ConfirmationState.CONFIRMED,
            ConfirmationState.LOCKED
        ):

            self.state = ConfirmationState.LOCKED

            return self.make_result(
                gesture,
                "Esperando autorizacion de nueva decision"
            )

        temporal = self.tracker.observe(
            player,
            gesture,
            timestamp,
            frame_id
        )

        # Un gesto previamente validado puede ser
        # cancelado por errores o interrupciones.

        if (
            self.validated_at is not None
            and temporal.state != GestureState.VALIDATED
        ):

            self.cancel_pending()

            return self.make_result(
                gesture,
                "Confirmacion pendiente cancelada"
            )

        self.candidate = temporal.candidate

        self.gesture_elapsed = temporal.elapsed

        self.gesture_progress = temporal.progress

        if temporal.state != GestureState.VALIDATED:

            self.state = ConfirmationState(
                temporal.state.value
            )

            self.release_started_at = None

            self.release_elapsed = 0.0

            return self.make_result(
                gesture,
                temporal.reason
            )

        if temporal.newly_validated:

            self.validated_at = timestamp

            self.state = ConfirmationState.WAIT_RELEASE

            return self.make_result(
                gesture,
                "Gesto validado; retire los dedos"
            )

        # Mantener los dedos no confirma la accion.

        if gesture == self.candidate:

            self.release_started_at = None

            self.release_elapsed = 0.0

            self.state = ConfirmationState.WAIT_RELEASE

            return self.make_result(
                gesture,
                "Esperando retirada de dedos"
            )

        # El tracker ya verifica que no exista un gesto
        # contrario, INVALID o interrupcion temporal.

        if gesture != Gesture.NONE:

            self.cancel_pending()

            return self.make_result(
                gesture,
                "Retirada invalida"
            )

        self.state = ConfirmationState.VERIFY_RELEASE

        if self.release_started_at is None:

            self.release_started_at = timestamp

            self.release_elapsed = 0.0

            return self.make_result(
                gesture,
                "Verificando zona despejada"
            )

        self.release_elapsed = (
            timestamp - self.release_started_at
        )

        if self.release_elapsed < self.release_seconds:

            return self.make_result(
                gesture,
                "Verificando retirada continua"
            )

        self.release_elapsed = self.release_seconds

        self.sequence += 1

        self.decision = GestureDecision(
            decision_id=self.sequence,
            player=self.player,
            gesture=self.candidate,
            validated_at=self.validated_at,
            confirmed_at=timestamp,
            frame_id=frame_id
        )

        self.state = ConfirmationState.CONFIRMED

        return self.make_result(
            gesture,
            "Decision gestual confirmada",
            newly_confirmed=True
        )
