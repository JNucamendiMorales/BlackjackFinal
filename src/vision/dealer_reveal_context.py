"""Validacion visual de la revelacion del dealer GAME-09."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.vision_observation import MIN_CONFIDENCE
from src.vision.vision_adapter import VisionFrame

from src.vision.temporal_card_tracker import (
    TrackerResult,
    StableCardCandidate,
)

from src.vision.dealer_visibility import DealerVisibility


@dataclass(frozen=True, slots=True)
class DealerRevealConfig:

    max_candidate_age: float = 0.50

    def __post_init__(self):

        value = self.max_candidate_age

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value <= 0
        ):

            raise ValueError(
                "Antiguedad maxima invalida."
            )


@dataclass(frozen=True, slots=True)
class DealerRevealRequest:

    round_number: int
    visible_label: str

    baseline_frame_id: int
    baseline_timestamp: float
    authorized_at: float

    remaining_before: int
    unknown_before: frozenset


@dataclass(frozen=True, slots=True)
class DealerRevealPlan:

    request: DealerRevealRequest

    visible_candidate: StableCardCandidate
    hidden_candidate: StableCardCandidate

    frame_id: int
    timestamp: float

    @property
    def label(self):

        return self.hidden_candidate.label

    @property
    def resulting_cards(self):

        return (
            self.visible_candidate.label,
            self.hidden_candidate.label,
        )


class DealerRevealContext:
    """Valida la identidad oculta sin modificar GameEngine."""

    def __init__(self, visibility, config=None):

        if not isinstance(
            visibility,
            DealerVisibility,
        ):

            raise ValueError(
                "Se requiere DealerVisibility."
            )

        if config is None:

            config = DealerRevealConfig()

        if not isinstance(
            config,
            DealerRevealConfig,
        ):

            raise ValueError(
                "Configuracion invalida."
            )

        self.visibility = visibility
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

    @staticmethod
    def _contains(bounds, corner):

        x1, y1, x2, y2 = bounds
        x, y = corner

        return (
            x1 <= x < x2
            and y1 <= y < y2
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

    @staticmethod
    def _player_zones(game):

        return tuple(
            f"PLAYER_{number}"
            for number in range(
                1, game.player_count + 1
            )
        )

    def begin(
        self,
        game,
        visual,
        *,
        authorized,
        now=None,
    ):
        """Autoriza una nueva etapa visual de revelacion."""

        if self._request is not None:

            raise ValueError(
                "Ya existe una revelacion activa."
            )

        if authorized is not True:

            raise ValueError(
                "Falta autorizar la revelacion."
            )

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if game.state != GameState.DEALER_REVEAL:

            raise ValueError(
                "El motor no espera revelacion."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya esta revelado."
            )

        if (
            GameEvent.HIDDEN_CARD_REVEALED
            not in game.allowed_events
        ):

            raise ValueError(
                "Revelacion no permitida."
            )

        if not isinstance(visual, VisionFrame):

            raise ValueError(
                "Fotograma invalido."
            )

        if now is None:

            now = monotonic()

        self._validate_time(
            visual.timestamp,
            now,
        )

        expected_zones = self._player_zones(game)

        if (
            len(visual.processed_zones)
            != len(expected_zones)
            or set(visual.processed_zones)
            != set(expected_zones)
        ):

            raise ValueError(
                "El dealer debe estar excluido antes de autorizar."
            )

        if any(
            observation.zone == "DEALER"
            for observation in visual.observations
        ):

            raise ValueError(
                "Observacion prematura del dealer."
            )

        snapshot = game.public_snapshot()

        cards = tuple(
            snapshot["dealer"]["cards"]
        )

        if (
            len(cards) != 2
            or cards[0] == "??"
            or cards[1] != "??"
        ):

            raise ValueError(
                "Mano oculta inconsistente."
            )

        if cards[0] in game.public_unknown_cards:

            raise ValueError(
                "Carta visible no registrada."
            )

        request = DealerRevealRequest(
            round_number=game.round_number,
            visible_label=cards[0],
            baseline_frame_id=visual.frame_id,
            baseline_timestamp=visual.timestamp,
            authorized_at=now,
            remaining_before=game.remaining_count,
            unknown_before=game.public_unknown_cards,
        )

        self._request = request
        self._game = game
        self._snapshot = snapshot

        return request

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

        matching = tuple(
            observation
            for observation in visual.observations
            if (
                observation.zone == candidate.zone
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
                "No existe autorizacion de revelacion."
            )

        if game is not self._game:

            raise ValueError(
                "Motor distinto al autorizado."
            )

        if (
            game.state != GameState.DEALER_REVEAL
            or game.dealer_revealed
        ):

            raise ValueError(
                "Revelacion fuera de contexto."
            )

        if (
            game.round_number != request.round_number
            or game.public_snapshot() != self._snapshot
            or game.remaining_count
                != request.remaining_before
            or game.public_unknown_cards
                != request.unknown_before
        ):

            raise ValueError(
                "El estado oficial cambio."
            )

        if (
            GameEvent.HIDDEN_CARD_REVEALED
            not in game.allowed_events
        ):

            raise ValueError(
                "Revelacion no permitida."
            )

        if not isinstance(visual, VisionFrame):

            raise ValueError(
                "Fotograma invalido."
            )

        if not isinstance(result, TrackerResult):

            raise ValueError(
                "Resultado temporal invalido."
            )

        if (
            result.frame_id != visual.frame_id
            or result.timestamp != visual.timestamp
        ):

            raise ValueError(
                "Vision y tracker inconsistentes."
            )

        if now is None:

            now = monotonic()

        self._validate_time(
            visual.timestamp,
            now,
        )

        if (
            visual.frame_id
                < request.baseline_frame_id + 10
            or visual.timestamp
                <= request.authorized_at
        ):

            raise ValueError(
                "Falta evidencia posterior a autorizacion."
            )

        expected_zones = (
            self._player_zones(game)
            + ("DEALER",)
        )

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

        if (
            len(observations) != 2
            or len(candidates) != 2
        ):

            raise ValueError(
                "Se requieren exactamente dos cartas estables del dealer."
            )

        for candidate in candidates:

            self._validate_candidate(
                candidate,
                visual,
            )

        if candidates[0].track_id == candidates[1].track_id:

            raise ValueError(
                "Identificadores temporales duplicados."
            )

        if candidates[0].label == candidates[1].label:

            raise ValueError(
                "Identidades duplicadas."
            )

        visible = tuple(
            card
            for card in candidates
            if self._contains(
                self.visibility.visible_bounds,
                card.corner,
            )
        )

        hidden = tuple(
            card
            for card in candidates
            if self._contains(
                self.visibility.restricted_bounds,
                card.corner,
            )
        )

        if len(visible) != 1 or len(hidden) != 1:

            raise ValueError(
                "Distribucion del dealer ambigua."
            )

        visible_candidate = visible[0]
        hidden_candidate = hidden[0]

        if visible_candidate.label != request.visible_label:

            raise ValueError(
                "La primera carta del dealer no coincide."
            )

        if (
            hidden_candidate.label
            not in request.unknown_before
        ):

            raise ValueError(
                "Identidad revelada previamente utilizada."
            )

        return DealerRevealPlan(
            request=request,
            visible_candidate=visible_candidate,
            hidden_candidate=hidden_candidate,
            frame_id=visual.frame_id,
            timestamp=visual.timestamp,
        )
