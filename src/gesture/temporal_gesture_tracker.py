from dataclasses import dataclass
from enum import Enum
import math

from src.gesture.gesture_detector import Gesture


class GestureState(str, Enum):

    INACTIVE = "INACTIVE"
    WAIT_CLEAR = "WAIT_CLEAR"
    WAITING = "WAITING"
    TRACKING = "TRACKING"
    VALIDATED = "VALIDATED"


@dataclass(frozen=True, slots=True)
class TemporalGestureConfig:

    required_seconds: float = 3.0
    max_frame_gap: float = 0.25

    def __post_init__(self):

        if (
            not math.isfinite(self.required_seconds)
            or self.required_seconds <= 0
        ):

            raise ValueError("Duracion invalida.")

        if (
            not math.isfinite(self.max_frame_gap)
            or self.max_frame_gap <= 0
            or self.max_frame_gap >= self.required_seconds
        ):

            raise ValueError("Intervalo invalido.")


@dataclass(frozen=True, slots=True)
class TemporalGestureResult:

    state: GestureState

    player: str | None

    observed: Gesture

    candidate: Gesture | None

    elapsed: float

    required: float

    progress: float

    newly_validated: bool

    reason: str


class TemporalGestureTracker:

    VALID_PLAYERS = frozenset({
        "PLAYER_1",
        "PLAYER_2",
        "PLAYER_3",
    })

    VALID_GESTURES = frozenset({
        Gesture.HIT,
        Gesture.STAY,
    })

    def __init__(self, config=None):

        self.config = config or TemporalGestureConfig()

        self.reset()

    def reset(self):

        self.state = GestureState.INACTIVE

        self.player = None

        self.candidate = None

        self.started_at = None

        self.last_timestamp = None

        self.last_frame_id = None

        self.elapsed = 0.0

    def activate(self, player):

        if player not in self.VALID_PLAYERS:

            raise ValueError("Jugador invalido.")

        self.reset()

        self.player = player

        self.state = GestureState.WAIT_CLEAR

    def deactivate(self):

        self.reset()

    def clear_evidence(self, require_clear=False):

        self.candidate = None

        self.started_at = None

        self.elapsed = 0.0

        self.state = (
            GestureState.WAIT_CLEAR
            if require_clear
            else GestureState.WAITING
        )

    def make_result(
        self,
        observed,
        reason,
        newly_validated=False
    ):

        return TemporalGestureResult(
            state=self.state,
            player=self.player,
            observed=observed,
            candidate=self.candidate,
            elapsed=self.elapsed,
            required=self.config.required_seconds,
            progress=min(
                1.0,
                self.elapsed
                / self.config.required_seconds
            ),
            newly_validated=newly_validated,
            reason=reason
        )

    def start_tracking(self, gesture, timestamp):

        self.candidate = gesture

        self.started_at = timestamp

        self.elapsed = 0.0

        self.state = GestureState.TRACKING

    def observe(
        self,
        player,
        gesture,
        timestamp,
        frame_id
    ):

        if not isinstance(gesture, Gesture):

            raise ValueError("Gesto invalido.")

        if self.state == GestureState.INACTIVE:

            return self.make_result(
                gesture,
                "Reconocimiento deshabilitado"
            )

        if player != self.player:

            return self.make_result(
                gesture,
                "Jugador no autorizado"
            )

        if (
            not math.isfinite(timestamp)
            or timestamp < 0
            or type(frame_id) is not int
            or frame_id < 0
        ):

            self.clear_evidence(require_clear=True)

            self.last_timestamp = None

            self.last_frame_id = None

            return self.make_result(
                gesture,
                "Observacion invalida"
            )

        if self.last_timestamp is not None:

            invalid_sequence = (
                timestamp <= self.last_timestamp
                or frame_id <= self.last_frame_id
            )

            if invalid_sequence:

                self.clear_evidence(
                    require_clear=True
                )

                return self.make_result(
                    gesture,
                    "Observacion repetida o atrasada"
                )

            interrupted = (
                timestamp - self.last_timestamp
                > self.config.max_frame_gap
                or frame_id != self.last_frame_id + 1
            )

            if interrupted:

                self.clear_evidence(
                    require_clear=True
                )

        self.last_timestamp = timestamp

        self.last_frame_id = frame_id

        if self.state == GestureState.WAIT_CLEAR:

            if gesture == Gesture.NONE:

                self.clear_evidence()

                return self.make_result(
                    gesture,
                    "Zona despejada"
                )

            return self.make_result(
                gesture,
                "Retire los dedos para comenzar"
            )

        if self.state == GestureState.VALIDATED:

            if gesture not in (
                self.candidate,
                Gesture.NONE
            ):

                self.clear_evidence(
                    require_clear=True
                )

                return self.make_result(
                    gesture,
                    "Validacion cancelada"
                )

            return self.make_result(
                gesture,
                "Gesto validado; accion pendiente"
            )

        if gesture == Gesture.NONE:

            self.clear_evidence()

            return self.make_result(
                gesture,
                "Esperando gesto"
            )

        if gesture == Gesture.INVALID:

            self.clear_evidence()

            return self.make_result(
                gesture,
                "Gesto invalido; contador reiniciado"
            )

        if gesture != self.candidate:

            self.start_tracking(
                gesture,
                timestamp
            )

            return self.make_result(
                gesture,
                "Iniciando evidencia continua"
            )

        self.elapsed = (
            timestamp - self.started_at
        )

        if (
            self.elapsed
            >= self.config.required_seconds
        ):

            self.elapsed = (
                self.config.required_seconds
            )

            self.state = GestureState.VALIDATED

            return self.make_result(
                gesture,
                "Tres segundos completados",
                newly_validated=True
            )

        return self.make_result(
            gesture,
            "Acumulando evidencia continua"
        )
