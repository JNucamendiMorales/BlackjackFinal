"""Contexto visual de cartas adicionales del dealer GAME-09."""

from dataclasses import dataclass
from math import hypot, isfinite
from time import monotonic

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.vision_config import VisionConfig
from src.vision.vision_observation import MIN_CONFIDENCE
from src.vision.vision_adapter import VisionFrame

from src.vision.temporal_card_tracker import (
    TrackerResult,
    StableCardCandidate,
)


@dataclass(frozen=True, slots=True)
class DealerAdditionalConfig:

    max_candidate_age: float = 0.50
    max_previous_movement: float = 30.0
    min_new_distance: float = 15.0

    def __post_init__(self):

        for value in (
            self.max_candidate_age,
            self.max_previous_movement,
            self.min_new_distance,
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):

                raise ValueError(
                    "Configuracion contextual invalida."
                )


@dataclass(frozen=True, slots=True)
class DealerAdditionalRequest:

    round_number: int
    card_number: int
    previous_cards: tuple

    baseline_frame_id: int
    baseline_timestamp: float
    requested_at: float

    remaining_before: int
    unknown_before: frozenset

    baseline_candidates: tuple


@dataclass(frozen=True, slots=True)
class DealerAdditionalPlan:

    request: DealerAdditionalRequest
    candidate: StableCardCandidate

    frame_id: int
    timestamp: float

    @property
    def label(self):

        return self.candidate.label

    @property
    def recipient(self):

        return "DEALER"

    @property
    def resulting_cards(self):

        return (
            self.request.previous_cards
            + (self.label,)
        )


class DealerAdditionalContext:

    """Valida una nueva carta sin modificar el motor oficial."""

    def __init__(self, vision_config, config=None):

        if not isinstance(
            vision_config,
            VisionConfig,
        ):

            raise ValueError(
                "Se requiere VisionConfig."
            )

        if config is None:

            config = DealerAdditionalConfig()

        if not isinstance(
            config,
            DealerAdditionalConfig,
        ):

            raise ValueError(
                "Configuracion invalida."
            )

        self.vision_config = vision_config
        self.config = config

        self._request = None
        self._game = None
        self._snapshot = None

    @property
    def request(self):

        return self._request

    def reset(self):

        self._request = None
        self._game = None
        self._snapshot = None

    def _validate_state(self, game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if game.state != GameState.DEALER_WAIT_CARD:

            raise ValueError(
                "El dealer no espera una carta."
            )

        if not game.dealer_revealed:

            raise ValueError(
                "El dealer todavia no fue revelado."
            )

        if game.expected_recipient != "DEALER":

            raise ValueError(
                "Destinatario oficial incorrecto."
            )

        if game.expected_card_number not in (3, 4, 5):

            raise ValueError(
                "Numero de carta invalido."
            )

        if (
            GameEvent.CARD_CONFIRMED
            not in game.allowed_events
        ):

            raise ValueError(
                "Registro oficial no permitido."
            )

        if game.remaining_count < 1:

            raise ValueError(
                "No hay cartas disponibles."
            )

    def _validate_time(self, timestamp, now):

        for value in (timestamp, now):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value < 0
            ):

                raise ValueError(
                    "Timestamp invalido."
                )

        age = now - timestamp

        if age < 0:

            raise ValueError(
                "Evidencia futura."
            )

        if age > self.config.max_candidate_age:

            raise ValueError(
                "Evidencia caducada."
            )

    def _validate_candidate(
        self,
        candidate,
        visual,
    ):

        if not isinstance(
            candidate,
            StableCardCandidate,
        ):

            raise ValueError(
                "Candidato invalido."
            )

        if (
            candidate.zone != "DEALER"
            or candidate.frame_id != visual.frame_id
            or candidate.timestamp != visual.timestamp
        ):

            raise ValueError(
                "Candidato fuera de contexto."
            )

        if (
            type(candidate.track_id) is not int
            or candidate.track_id < 1
        ):

            raise ValueError(
                "Identificador temporal invalido."
            )

        for metric in (
            candidate.current_confidence,
            candidate.mean_confidence,
            candidate.mean_margin,
            candidate.agreement,
        ):

            if (
                isinstance(metric, bool)
                or not isinstance(metric, (int, float))
                or not isfinite(metric)
                or not 0 <= metric <= 1
            ):

                raise ValueError(
                    "Metrica temporal invalida."
                )

        if (
            candidate.current_confidence <= MIN_CONFIDENCE
            or candidate.mean_confidence <= MIN_CONFIDENCE
        ):

            raise ValueError(
                "Confianza insuficiente."
            )

        if (
            type(candidate.observations) is not int
            or candidate.observations != 10
        ):

            raise ValueError(
                "Ventana temporal incompleta."
            )

        if (
            type(candidate.matching_observations) is not int
            or not 8 <= candidate.matching_observations <= 10
        ):

            raise ValueError(
                "Coincidencias insuficientes."
            )

        if (
            candidate.agreement < 0.80
            or abs(
                candidate.agreement
                - candidate.matching_observations / 10
            ) > 1e-9
        ):

            raise ValueError(
                "Acuerdo temporal insuficiente."
            )

        if candidate.mean_margin < 0.15:

            raise ValueError(
                "Margen insuficiente."
            )

        zone = self.vision_config.zone("DEALER")

        if not zone.contains(*candidate.corner):

            raise ValueError(
                "Carta fuera de la zona del dealer."
            )

        matching = tuple(
            observation
            for observation in visual.observations
            if (
                observation.zone == "DEALER"
                and observation.label == candidate.label
                and observation.corner == candidate.corner
                and observation.confidence
                    == candidate.current_confidence
                and observation.frame_id == visual.frame_id
                and observation.timestamp == visual.timestamp
            )
        )

        if len(matching) != 1:

            raise ValueError(
                "Observacion actual ambigua."
            )

        if not matching[0].passes_confidence:

            raise ValueError(
                "Observacion actual insuficiente."
            )

    def _validate_evidence(
        self,
        game,
        visual,
        result,
        now,
    ):

        if not isinstance(visual, VisionFrame):

            raise ValueError(
                "Fotograma invalido."
            )

        if not isinstance(result, TrackerResult):

            raise ValueError(
                "Resultado temporal invalido."
            )

        if (
            visual.frame_id != result.frame_id
            or visual.timestamp != result.timestamp
        ):

            raise ValueError(
                "Vision y tracker inconsistentes."
            )

        self._validate_time(
            visual.timestamp,
            now,
        )

        expected_zones = tuple(
            f"PLAYER_{number}"
            for number in range(
                1, game.player_count + 1
            )
        ) + ("DEALER",)

        if (
            len(visual.processed_zones)
            != len(expected_zones)
            or set(visual.processed_zones)
            != set(expected_zones)
        ):

            raise ValueError(
                "Zonas procesadas incompatibles."
            )

        if any(
            observation.zone not in expected_zones
            for observation in visual.observations
        ):

            raise ValueError(
                "Observacion en zona inactiva."
            )

        observations = visual.observations_for(
            "DEALER"
        )

        candidates = result.candidates_for(
            "DEALER"
        )

        if len(observations) != len(candidates):

            raise ValueError(
                "Existen cartas inestables del dealer."
            )

        for candidate in candidates:

            self._validate_candidate(
                candidate,
                visual,
            )

        track_ids = {
            candidate.track_id
            for candidate in candidates
        }

        if len(track_ids) != len(candidates):

            raise ValueError(
                "Identificadores temporales duplicados."
            )

        labels = {
            candidate.label
            for candidate in candidates
        }

        if len(labels) != len(candidates):

            raise ValueError(
                "Identidades duplicadas."
            )

        return tuple(candidates)

    def begin(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):
        """Captura la referencia anterior a una nueva carta."""

        if self._request is not None:

            raise ValueError(
                "Ya existe una solicitud activa."
            )

        self._validate_state(game)

        if now is None:

            now = monotonic()

        candidates = self._validate_evidence(
            game,
            visual,
            result,
            now,
        )

        snapshot = game.public_snapshot()

        previous_cards = tuple(
            snapshot["dealer"]["cards"]
        )

        if (
            len(previous_cards)
            != game.expected_card_number - 1
            or "??" in previous_cards
            or len(set(previous_cards))
                != len(previous_cards)
        ):

            raise ValueError(
                "Mano oficial anterior inconsistente."
            )

        if len(candidates) != len(previous_cards):

            raise ValueError(
                "Cantidad de cartas anteriores incorrecta."
            )

        observed_labels = {
            candidate.label
            for candidate in candidates
        }

        if observed_labels != set(previous_cards):

            raise ValueError(
                "La mano anterior no coincide."
            )

        if observed_labels & game.public_unknown_cards:

            raise ValueError(
                "Existen identidades oficiales inconsistentes."
            )

        request = DealerAdditionalRequest(
            round_number=game.round_number,
            card_number=game.expected_card_number,
            previous_cards=previous_cards,
            baseline_frame_id=visual.frame_id,
            baseline_timestamp=visual.timestamp,
            requested_at=now,
            remaining_before=game.remaining_count,
            unknown_before=game.public_unknown_cards,
            baseline_candidates=candidates,
        )

        self._request = request
        self._game = game
        self._snapshot = snapshot

        return request

    def validate(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):

        request = self._request

        if request is None:

            raise ValueError(
                "No existe solicitud contextual."
            )

        if game is not self._game:

            raise ValueError(
                "Motor distinto al autorizado."
            )

        self._validate_state(game)

        if (
            game.round_number != request.round_number
            or game.expected_card_number
                != request.card_number
            or game.remaining_count
                != request.remaining_before
            or game.public_unknown_cards
                != request.unknown_before
            or game.public_snapshot()
                != self._snapshot
        ):

            raise ValueError(
                "El estado oficial cambio."
            )

        if now is None:

            now = monotonic()

        candidates = self._validate_evidence(
            game,
            visual,
            result,
            now,
        )

        if (
            visual.frame_id
                < request.baseline_frame_id + 10
            or visual.timestamp
                <= request.requested_at
        ):

            raise ValueError(
                "Falta evidencia posterior a solicitud."
            )

        if len(candidates) != request.card_number:

            raise ValueError(
                "Cantidad de cartas del dealer incorrecta."
            )

        current = {
            card.label: card
            for card in candidates
        }

        previous = {
            card.label: card
            for card in request.baseline_candidates
        }

        # Las identidades anteriores deben conservarse.
        # El dealer puede reorganizar fisicamente su mano.

        for label in previous:

            if label not in current:

                raise ValueError(
                    "Carta anterior no reconciliada: "
                    + label
                )

        new_labels = (
            set(current)
            - set(previous)
        )

        if len(new_labels) != 1:

            raise ValueError(
                "Se requiere exactamente una carta nueva."
            )

        label = next(iter(new_labels))

        if label not in request.unknown_before:

            raise ValueError(
                "Carta nueva previamente utilizada."
            )

        candidate = current[label]

        # Comprobar separacion entre todas las cartas
        # actuales, independientemente de su orden anterior.

        current_cards = tuple(current.values())

        for index, first in enumerate(current_cards):

            for second in current_cards[index + 1:]:

                distance = hypot(
                    first.corner[0] - second.corner[0],
                    first.corner[1] - second.corner[1],
                )

                if (
                    distance
                    <= self.config.min_new_distance
                ):

                    raise ValueError(
                        "Cartas del dealer demasiado cerca: "
                        + first.label
                        + " / "
                        + second.label
                    )

        return DealerAdditionalPlan(
            request=request,
            candidate=candidate,
            frame_id=visual.frame_id,
            timestamp=visual.timestamp,
        )
