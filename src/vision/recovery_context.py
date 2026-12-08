"""Contexto visual de recuperacion para GAME-09."""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from time import monotonic

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.vision_config import VisionConfig

from src.vision.vision_observation import (
    MIN_CONFIDENCE,
)

from src.vision.vision_adapter import VisionFrame

from src.vision.temporal_card_tracker import (
    TemporalCardTracker,
    TrackerConfig,
)

from src.interface.round_event_history import (
    RoundEventHistory,
)

from src.interface.round_reconstruction import (
    CardAuthority,
    CardCorrection,
)


class RecoveryOutcome(str, Enum):

    UNCHANGED = "UNCHANGED"

    CORRECTION = "CORRECTION"


@dataclass(frozen=True, slots=True)
class RecoveryRequest:

    round_number: int

    recipient: str

    official_cards: tuple[str, ...]

    baseline_frame_id: int

    baseline_timestamp: float

    requested_at: float

    remaining_before: int

    unknown_before: frozenset[str]

    history_count: int


@dataclass(frozen=True, slots=True)
class RecoveryPlan:

    request: RecoveryRequest

    outcome: RecoveryOutcome

    observed_cards: tuple[str, ...]

    correction: CardCorrection | None

    candidates: tuple

    frame_id: int

    timestamp: float

    @property
    def recipient(self):

        return self.request.recipient

    @property
    def requires_correction(self):

        return self.outcome == RecoveryOutcome.CORRECTION

    @property
    def resulting_cards(self):

        if self.correction is None:

            return self.request.official_cards

        cards = list(
            self.request.official_cards
        )

        cards[
            self.correction.card_number - 1
        ] = self.correction.new_label

        return tuple(cards)


class RecoveryContext:

    """Obtiene evidencia nueva sin modificar el motor oficial."""

    MAX_CANDIDATE_AGE = 0.50

    def __init__(
        self,
        vision_config,
        authority=CardAuthority.CNN_ONLY,
    ):

        if not isinstance(
            vision_config,
            VisionConfig,
        ):

            raise ValueError(
                "Configuracion visual invalida."
            )

        if not isinstance(
            authority,
            CardAuthority,
        ):

            raise ValueError(
                "Fuente de autoridad invalida."
            )

        self.vision_config = vision_config

        self._authority = authority

        # Tracker independiente de la partida normal.
        # Solo recibe fotogramas posteriores al rechazo.

        self._last_accepted_frame_id = None

        self._last_accepted_timestamp = None

        self._tracker = TemporalCardTracker(
            TrackerConfig(
                window_size=10,
                min_matches=8,
                min_agreement=0.80,
                min_margin=0.15,
                max_distance=15.0,
                max_missing=3,
                max_frame_gap=0.50,
            )
        )

        self._request = None

        self._game = None

        self._history = None

        self._snapshot = None

        self._records = None

        self._latest_visual = None

        self._latest_result = None

    @property
    def authority(self):

        return self._authority

    @property
    def request(self):

        return self._request

    @property
    def latest_result(self):

        return self._latest_result

    def reset(self):

        self._last_accepted_frame_id = None

        self._last_accepted_timestamp = None

        self._tracker.reset()

        self._request = None

        self._game = None

        self._history = None

        self._snapshot = None

        self._records = None

        self._latest_visual = None

        self._latest_result = None

    def reset_evidence(self):

        """Reinicia reconocimiento sin cancelar la recuperacion."""

        if self.request is None:

            raise ValueError(
                "No existe recuperacion activa."
            )

        self._tracker.reset()

        self._latest_visual = None

        self._latest_result = None

    def _require_cnn(self):

        if self.authority != CardAuthority.CNN_ONLY:

            raise ValueError(
                "La recuperacion visual no tiene autoridad NFC."
            )

    @staticmethod
    def _validate_number(value):

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value < 0
        ):

            raise ValueError(
                "Valor temporal invalido."
            )

    def _validate_time(
        self,
        timestamp,
        now,
    ):

        self._validate_number(timestamp)

        self._validate_number(now)

        age = now - timestamp

        if age < 0:

            raise ValueError(
                "Evidencia futura."
            )

        if age > self.MAX_CANDIDATE_AGE:

            raise ValueError(
                "Evidencia caducada."
            )

    @staticmethod
    def _validate_state(game):

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Estado incompatible con recuperacion visual."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya fue revelado."
            )

    @staticmethod
    def _validate_recipient(
        game,
        recipient,
    ):

        snapshot = game.public_snapshot()

        players = snapshot["players"]

        if recipient not in players:

            raise ValueError(
                "Jugador de recuperacion invalido."
            )

        data = players[recipient]

        if data["status"] not in (
            "PLAYING",
            "BLACKJACK",
            "BUST",
            "TWENTY_ONE",
            "CARD_LIMIT",
        ):

            raise ValueError(
                "Mano fuera del contexto de recuperacion."
            )

        if (
            data["status"] == "PLAYING"
            and recipient != game.active_player
        ):

            raise ValueError(
                "El jugador no tiene el turno activo."
            )

        cards = tuple(data["cards"])

        if not 2 <= len(cards) <= 4:

            raise ValueError(
                "Cantidad oficial de cartas invalida."
            )

        return cards

    def begin(
        self,
        game,
        history,
        recipient,
        visual,
        *,
        rejected,
        now=None,
    ):

        """Inicia recuperacion tras un rechazo explicito."""

        self._require_cnn()

        if rejected is not True:

            raise ValueError(
                "Se requiere rechazo explicito de la mano."
            )

        if self.request is not None:

            raise ValueError(
                "Ya existe recuperacion activa."
            )

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if not isinstance(history, RoundEventHistory):

            raise ValueError(
                "Historial oficial invalido."
            )

        if not isinstance(visual, VisionFrame):

            raise ValueError(
                "Fotograma de referencia invalido."
            )

        history.verify_current(game)

        self._validate_state(game)

        cards = self._validate_recipient(
            game,
            recipient,
        )

        if (
            type(visual.frame_id) is not int
            or visual.frame_id < 0
        ):

            raise ValueError(
                "Identificador de fotograma invalido."
            )

        if now is None:

            now = monotonic()

        self._validate_time(
            visual.timestamp,
            now,
        )

        names = tuple(
            game.public_snapshot()["players"]
        )

        if (
            len(visual.processed_zones) != len(names)
            or set(visual.processed_zones) != set(names)
            or any(
                observation.zone not in names
                for observation in visual.observations
            )
        ):

            raise ValueError(
                "Dealer debe permanecer excluido."
            )

        request = RecoveryRequest(
            round_number=game.round_number,
            recipient=recipient,
            official_cards=cards,
            baseline_frame_id=visual.frame_id,
            baseline_timestamp=visual.timestamp,
            requested_at=now,
            remaining_before=game.remaining_count,
            unknown_before=game.public_unknown_cards,
            history_count=history.count,
        )

        self._tracker.reset()

        self._game = game

        self._history = history

        self._snapshot = game.public_snapshot()

        self._records = history.records

        self._request = request

        self._last_accepted_frame_id = visual.frame_id

        self._last_accepted_timestamp = now

        self._latest_visual = None

        self._latest_result = None

        return request

    def _verify_current(
        self,
        game,
        history,
    ):

        self._require_cnn()

        request = self.request

        if request is None:

            raise ValueError(
                "No existe recuperacion activa."
            )

        if game is not self._game:

            raise ValueError(
                "El motor de recuperacion cambio."
            )

        if history is not self._history:

            raise ValueError(
                "El historial de recuperacion cambio."
            )

        self._validate_state(game)

        history.verify_current(game)

        if (
            game.public_snapshot() != self._snapshot
            or game.public_unknown_cards != request.unknown_before
            or game.remaining_count != request.remaining_before
            or game.round_number != request.round_number
            or history.count != request.history_count
            or history.records != self._records
        ):

            raise ValueError(
                "El contexto oficial de recuperacion cambio."
            )

    def observe(
        self,
        game,
        history,
        visual,
        *,
        now=None,
    ):

        """Incorpora exclusivamente evidencia posterior al rechazo."""

        self._verify_current(
            game,
            history,
        )

        try:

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

            if (
                type(visual.frame_id) is not int
                or visual.frame_id <= self.request.baseline_frame_id
                or visual.timestamp <= self.request.requested_at
            ):

                raise ValueError(
                    "Evidencia anterior al rechazo."
                )

            if (
                visual.frame_id <= self._last_accepted_frame_id
                or visual.timestamp <= self._last_accepted_timestamp
            ):

                raise ValueError(
                    "Fotograma repetido o fuera de orden."
                )

            names = tuple(
                self._snapshot["players"]
            )

            if (
                len(visual.processed_zones) != len(names)
                or set(visual.processed_zones) != set(names)
            ):

                raise ValueError(
                    "Dealer debe permanecer excluido."
                )

            for observation in visual.observations:

                if observation.zone not in names:

                    raise ValueError(
                        "Observacion fuera de zonas activas."
                    )

                zone = self.vision_config.zone(
                    observation.zone
                )

                if not zone.contains(*observation.corner):

                    raise ValueError(
                        "Observacion fuera de su zona."
                    )

            result = self._tracker.update(
                visual
            )

        except ValueError:

            # Nunca conservar una propuesta anterior
            # despues de recibir evidencia invalida.

            self.reset_evidence()

            raise

        self._last_accepted_frame_id = visual.frame_id

        self._last_accepted_timestamp = visual.timestamp

        self._latest_visual = visual

        self._latest_result = result

        return result

    def _validate_candidates(self):

        visual = self._latest_visual

        result = self._latest_result

        if visual is None or result is None:

            raise ValueError(
                "No existe evidencia nueva."
            )

        if (
            result.frame_id != visual.frame_id
            or result.timestamp != visual.timestamp
        ):

            raise ValueError(
                "Evidencia temporal inconsistente."
            )

        candidates = result.candidates

        expected_count = sum(
            len(data["cards"])
            for data in self._snapshot["players"].values()
        )

        if len(visual.observations) != expected_count:

            raise ValueError(
                "Cantidad de cartas detectadas incorrecta."
            )

        if len(candidates) != expected_count:

            raise ValueError(
                "Falta estabilidad temporal."
            )

        labels = tuple(
            card.label for card in candidates
        )

        ids = tuple(
            card.track_id for card in candidates
        )

        if len(set(labels)) != len(labels):

            raise ValueError(
                "Identidades duplicadas."
            )

        if len(set(ids)) != len(ids):

            raise ValueError(
                "Identificadores temporales duplicados."
            )

        matched_observations = set()

        for card in candidates:

            if (
                card.frame_id != visual.frame_id
                or card.timestamp != visual.timestamp
                or card.observations != 10
                or not 8 <= card.matching_observations <= 10
                or card.current_confidence <= MIN_CONFIDENCE
                or card.mean_confidence <= MIN_CONFIDENCE
                or card.mean_margin < 0.15
                or card.agreement < 0.80
                or abs(
                    card.agreement
                    - card.matching_observations / 10
                ) > 1e-9
            ):

                raise ValueError(
                    "Candidato temporal insuficiente."
                )

            if card.zone not in self._snapshot["players"]:

                raise ValueError(
                    "Candidato en zona inactiva."
                )

            matches = [

                index

                for index, observation
                in enumerate(visual.observations)

                if (
                    observation.zone == card.zone
                    and observation.label == card.label
                    and observation.corner == card.corner
                    and observation.confidence
                        == card.current_confidence
                    and observation.frame_id == visual.frame_id
                    and observation.timestamp == visual.timestamp
                )

            ]

            if len(matches) != 1:

                raise ValueError(
                    "Observacion actual ambigua."
                )

            index = matches[0]

            if index in matched_observations:

                raise ValueError(
                    "Observacion reutilizada."
                )

            matched_observations.add(index)

        return tuple(candidates)

    def validate(
        self,
        game,
        history,
        *,
        now=None,
    ):

        """Genera una propuesta sin modificar motor ni historial."""

        self._verify_current(
            game,
            history,
        )

        if self._latest_visual is None:

            raise ValueError(
                "No existe evidencia posterior al rechazo."
            )

        if now is None:

            now = monotonic()

        self._validate_time(
            self._latest_visual.timestamp,
            now,
        )

        candidates = self._validate_candidates()

        request = self.request

        for name, data in self._snapshot["players"].items():

            observed = Counter(
                card.label
                for card in candidates
                if card.zone == name
            )

            official = Counter(data["cards"])

            if sum(observed.values()) != sum(official.values()):

                raise ValueError(
                    f"Cantidad incorrecta en {name}."
                )

            if (
                name != request.recipient
                and observed != official
            ):

                raise ValueError(
                    f"Otra mano presenta discrepancias: {name}"
                )

        observed_cards = tuple(
            card.label
            for card in candidates
            if card.zone == request.recipient
        )

        official = Counter(
            request.official_cards
        )

        observed = Counter(
            observed_cards
        )

        correction = None

        if official == observed:

            outcome = RecoveryOutcome.UNCHANGED

        else:

            missing = tuple(
                (official - observed).elements()
            )

            added = tuple(
                (observed - official).elements()
            )

            if len(missing) != 1 or len(added) != 1:

                raise ValueError(
                    "Se requiere exactamente una discrepancia."
                )

            old_label = missing[0]

            new_label = added[0]

            if new_label not in game.public_unknown_cards:

                raise ValueError(
                    "Nueva identidad previamente utilizada."
                )

            card_number = (
                request.official_cards.index(old_label) + 1
            )

            records = tuple(

                record

                for record in history.records

                if (
                    record.event == GameEvent.CARD_CONFIRMED
                    and record.recipient == request.recipient
                    and record.card_number == card_number
                    and record.payload == old_label
                )

            )

            if len(records) != 1:

                raise ValueError(
                    "Evento historico de carta ambiguo."
                )

            record = records[0]

            correction = CardCorrection(
                sequence=record.sequence,
                recipient=request.recipient,
                card_number=card_number,
                old_label=old_label,
                new_label=new_label,
            )

            outcome = RecoveryOutcome.CORRECTION

        return RecoveryPlan(
            request=request,
            outcome=outcome,
            observed_cards=observed_cards,
            correction=correction,
            candidates=candidates,
            frame_id=self._latest_visual.frame_id,
            timestamp=self._latest_visual.timestamp,
        )
