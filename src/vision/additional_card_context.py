"""Validacion contextual de cartas adicionales GAME-09."""

from collections import Counter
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
class AdditionalCardConfig:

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
class HitRequest:

    round_number: int
    recipient: str
    card_number: int

    previous_cards: tuple

    baseline_frame_id: int
    baseline_timestamp: float
    requested_at: float

    remaining_before: int
    unknown_before: frozenset

    baseline_candidates: tuple


@dataclass(frozen=True, slots=True)
class AdditionalCardPlan:

    request: HitRequest
    candidate: StableCardCandidate

    frame_id: int
    timestamp: float

    @property
    def label(self):

        return self.candidate.label

    @property
    def recipient(self):

        return self.request.recipient

    @property
    def resulting_cards(self):

        return (
            self.request.previous_cards
            + (self.candidate.label,)
        )


class AdditionalCardContext:
    """Valida un HIT sin consumir cartas del motor."""

    def __init__(self, vision_config, config=None):

        if not isinstance(
            vision_config,
            VisionConfig,
        ):

            raise ValueError(
                "Se requiere VisionConfig."
            )

        if config is None:

            config = AdditionalCardConfig()

        if not isinstance(
            config,
            AdditionalCardConfig,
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

    @staticmethod
    def _distance(a, b):

        return hypot(
            a[0] - b[0],
            a[1] - b[1],
        )

    def _validate_time(
        self,
        timestamp,
        now,
    ):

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
            candidate.frame_id != visual.frame_id
            or candidate.timestamp != visual.timestamp
        ):

            raise ValueError(
                "Candidato de otro fotograma."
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

        zone = self.vision_config.zone(
            candidate.zone
        )

        if not zone.contains(*candidate.corner):

            raise ValueError(
                "Carta fuera de su zona."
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
            result.frame_id != visual.frame_id
            or result.timestamp != visual.timestamp
        ):

            raise ValueError(
                "Vision y tracker inconsistentes."
            )

        self._validate_time(
            visual.timestamp,
            now,
        )

        names = tuple(
            f"PLAYER_{number}"
            for number in range(
                1, game.player_count + 1
            )
        )

        if (
            len(visual.processed_zones) != len(names)
            or set(visual.processed_zones) != set(names)
        ):

            raise ValueError(
                "Zonas incompatibles. Dealer debe estar excluido."
            )

        candidates = result.candidates

        if len(candidates) != len(visual.observations):

            raise ValueError(
                "Existen observaciones no estables."
            )

        ids = tuple(
            card.track_id
            for card in candidates
        )

        if (
            any(
                type(value) is not int or value < 1
                for value in ids
            )
            or len(set(ids)) != len(ids)
        ):

            raise ValueError(
                "Identificadores temporales invalidos."
            )

        labels = tuple(
            card.label
            for card in candidates
        )

        if len(set(labels)) != len(labels):

            raise ValueError(
                "Identidades duplicadas."
            )

        for card in candidates:

            if card.zone not in names:

                raise ValueError(
                    "Carta en zona inactiva."
                )

            self._validate_candidate(
                card,
                visual,
            )

        return candidates

    def validate_player_table(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):

        """Reconcilia evidencia estable y manos oficiales.

        Devuelve una tupla con los jugadores cuyas
        identidades visuales difieren de las oficiales.

        Una tupla vacia significa reconciliacion completa.

        Evidencia insuficiente, caducada o ambigua
        produce ValueError.

        No modifica el motor ni crea solicitudes HIT.
        """

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor de juego invalido."
            )

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Reconciliacion fuera de contexto."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya fue revelado."
            )

        if self.request is not None:

            raise ValueError(
                "Existe una solicitud adicional activa."
            )

        if now is None:

            now = monotonic()

        candidates = self._validate_evidence(
            game,
            visual,
            result,
            now,
        )

        snapshot = game.public_snapshot()

        players = snapshot["players"]

        expected_count = sum(
            len(data["cards"])
            for data in players.values()
        )

        if (
            len(candidates) != expected_count
            or len(visual.observations) != expected_count
        ):

            raise ValueError(
                "Cantidad visual de cartas incompleta o excedida."
            )

        official_labels = tuple(
            label
            for data in players.values()
            for label in data["cards"]
        )

        if len(set(official_labels)) != expected_count:

            raise ValueError(
                "Identidades oficiales inconsistentes."
            )

        mismatches = []

        for name, data in players.items():

            official = tuple(
                data["cards"]
            )

            observed = tuple(
                card.label
                for card in candidates
                if card.zone == name
            )

            if len(observed) != len(official):

                raise ValueError(
                    f"Cantidad de cartas incompatible: {name}"
                )

            # Comparar identidades sin depender
            # del orden de deteccion o los IDs del tracker.

            if Counter(observed) != Counter(official):

                mismatches.append(name)

        return tuple(mismatches)


    def begin(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):
        """Conserva referencia visual al iniciar un HIT."""

        if self._request is not None:

            raise ValueError(
                "Ya existe una solicitud activa."
            )

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor de juego invalido."
            )

        if game.state != GameState.PLAYER_WAIT_CARD:

            raise ValueError(
                "No existe una solicitud HIT oficial."
            )

        if GameEvent.CARD_CONFIRMED not in game.allowed_events:

            raise ValueError(
                "Registro de carta no permitido."
            )

        if now is None:

            now = monotonic()

        candidates = self._validate_evidence(
            game,
            visual,
            result,
            now,
        )

        snapshot = game.public_snapshot()

        recipient = game.expected_recipient

        if (
            recipient != game.active_player
            or recipient not in snapshot["players"]
        ):

            raise ValueError(
                "Destinatario oficial invalido."
            )

        previous_cards = tuple(
            snapshot["players"][recipient]["cards"]
        )

        if (
            game.expected_card_number
            != len(previous_cards) + 1
        ):

            raise ValueError(
                "Numero esperado inconsistente."
            )

        if game.expected_card_number not in (3, 4):

            raise ValueError(
                "Limite de cartas incompatible."
            )

        if game.remaining_count < 1:

            raise ValueError(
                "No existen cartas disponibles."
            )

        # Verificar todas las manos antes de entregar HIT.

        for name, data in snapshot["players"].items():

            official = Counter(data["cards"])

            observed = Counter(
                card.label
                for card in candidates
                if card.zone == name
            )

            if observed != official:

                raise ValueError(
                    f"Mano inicial no reconciliada: {name}"
                )

        request = HitRequest(
            round_number=game.round_number,
            recipient=recipient,
            card_number=game.expected_card_number,
            previous_cards=previous_cards,
            baseline_frame_id=visual.frame_id,
            baseline_timestamp=visual.timestamp,
            requested_at=now,
            remaining_before=game.remaining_count,
            unknown_before=game.public_unknown_cards,
            baseline_candidates=tuple(candidates),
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
        """Prepara una unica carta adicional validada."""

        request = self._request

        if request is None:

            raise ValueError(
                "No existe solicitud contextual."
            )

        if game is not self._game:

            raise ValueError(
                "Motor distinto al de la solicitud."
            )

        if game.state != GameState.PLAYER_WAIT_CARD:

            raise ValueError(
                "El motor no espera una carta."
            )

        if (
            game.public_snapshot() != self._snapshot
            or game.public_unknown_cards
                != request.unknown_before
            or game.remaining_count
                != request.remaining_before
        ):

            raise ValueError(
                "La solicitud oficial cambio."
            )

        if (
            game.round_number != request.round_number
            or game.expected_recipient != request.recipient
            or game.expected_card_number != request.card_number
        ):

            raise ValueError(
                "Contexto oficial inconsistente."
            )

        if GameEvent.CARD_CONFIRMED not in game.allowed_events:

            raise ValueError(
                "Registro no permitido."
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
            visual.frame_id < request.baseline_frame_id + 10
            or visual.timestamp <= request.requested_at
        ):

            raise ValueError(
                "Falta evidencia posterior al HIT."
            )

        baseline = {
            (card.zone, card.label): card
            for card in request.baseline_candidates
        }

        current = {
            (card.zone, card.label): card
            for card in candidates
        }

        # Todas las cartas antiguas deben conservar
        # su identidad y zona.

        for key, previous in baseline.items():

            if key not in current:

                raise ValueError(
                    f"Carta anterior no reconciliada: {key}"
                )

            observed = current[key]

            movement = self._distance(
                previous.corner,
                observed.corner,
            )

            if movement > self.config.max_previous_movement:

                raise ValueError(
                    f"Movimiento excesivo de carta anterior: {key}"
                )

        # Buscar exclusivamente incorporaciones nuevas.

        additions = tuple(
            card
            for key, card in current.items()
            if key not in baseline
        )

        if len(additions) != 1:

            raise ValueError(
                "Se requiere exactamente una carta nueva."
            )

        candidate = additions[0]

        if candidate.zone != request.recipient:

            raise ValueError(
                "Carta nueva en destinatario incorrecto."
            )

        if candidate.label not in request.unknown_before:

            raise ValueError(
                "Carta nueva previamente utilizada."
            )

        if candidate.label not in game.public_unknown_cards:

            raise ValueError(
                "Identidad no disponible."
            )

        for previous in request.baseline_candidates:

            if previous.zone != candidate.zone:

                continue

            distance = self._distance(
                previous.corner,
                candidate.corner,
            )

            if distance <= self.config.min_new_distance:

                raise ValueError(
                    "Posicion de carta nueva ambigua."
                )

        recipient_cards = tuple(
            card
            for card in candidates
            if card.zone == request.recipient
        )

        if len(recipient_cards) != request.card_number:

            raise ValueError(
                "Cantidad final de cartas incorrecta."
            )

        return AdditionalCardPlan(
            request=request,
            candidate=candidate,
            frame_id=visual.frame_id,
            timestamp=visual.timestamp,
        )
