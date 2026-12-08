"""Validacion contextual del reparto inicial GAME-09."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState

from src.vision.vision_observation import MIN_CONFIDENCE
from src.vision.vision_adapter import VisionFrame

from src.vision.temporal_card_tracker import (
    TrackerResult,
    StableCardCandidate,
)

from src.vision.dealer_visibility import (
    DealerVisibility,
)


@dataclass(frozen=True, slots=True)
class CardContextConfig:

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
class InitialDealPlan:

    round_number: int
    player_count: int

    frame_id: int
    timestamp: float

    player_hands: tuple
    dealer_visible: StableCardCandidate

    hidden_reserved: bool

    remaining_before: int
    unknown_before: frozenset

    @property
    def visible_count(self):

        return (
            sum(
                len(cards)
                for _, cards in self.player_hands
            )
            + 1
        )

    @property
    def physical_count(self):

        return self.visible_count + int(
            self.hidden_reserved
        )

    @property
    def labels(self):

        return tuple(
            card.label
            for _, cards in self.player_hands
            for card in cards
        ) + (self.dealer_visible.label,)

    def cards_for(self, zone):

        if zone == "DEALER":

            return (self.dealer_visible,)

        for name, cards in self.player_hands:

            if name == zone:

                return cards

        raise ValueError(
            f"Zona inexistente: {zone}"
        )


class CardContext:
    """Valida evidencia visual sin modificar GameEngine."""

    def __init__(
        self,
        visibility,
        config=None,
    ):

        if not isinstance(
            visibility,
            DealerVisibility,
        ):

            raise ValueError(
                "Se requiere DealerVisibility."
            )

        if config is None:

            config = CardContextConfig()

        if not isinstance(
            config,
            CardContextConfig,
        ):

            raise ValueError(
                "Configuracion contextual invalida."
            )

        self.visibility = visibility
        self.config = config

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
                "Evidencia con timestamp futuro."
            )

        if age > self.config.max_candidate_age:

            raise ValueError(
                "Evidencia visual caducada."
            )

    def _validate_candidate(
        self,
        candidate,
        visual_frame,
    ):

        if not isinstance(
            candidate,
            StableCardCandidate,
        ):

            raise ValueError(
                "Candidato temporal invalido."
            )

        if (
            candidate.frame_id != visual_frame.frame_id
            or candidate.timestamp != visual_frame.timestamp
        ):

            raise ValueError(
                "Candidato de otro fotograma."
            )

        for value in (
            candidate.current_confidence,
            candidate.mean_confidence,
            candidate.mean_margin,
            candidate.agreement,
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or not 0 <= value <= 1
            ):

                raise ValueError(
                    "Metrica temporal invalida."
                )

        if candidate.current_confidence <= MIN_CONFIDENCE:

            raise ValueError(
                "Confianza actual insuficiente."
            )

        if candidate.mean_confidence <= MIN_CONFIDENCE:

            raise ValueError(
                "Confianza media insuficiente."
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

        expected_agreement = (
            candidate.matching_observations
            / candidate.observations
        )

        if (
            candidate.agreement < 0.80
            or abs(
                candidate.agreement
                - expected_agreement
            ) > 1e-9
        ):

            raise ValueError(
                "Acuerdo temporal invalido."
            )

        if candidate.mean_margin < 0.15:

            raise ValueError(
                "Margen medio insuficiente."
            )

        zone = (
            self.visibility
            .vision_config
            .zone(candidate.zone)
        )

        if not zone.contains(
            *candidate.corner
        ):

            raise ValueError(
                "Candidato fuera de su zona."
            )

        matching = tuple(
            observation
            for observation in visual_frame.observations
            if (
                observation.zone == candidate.zone
                and observation.label == candidate.label
                and observation.corner == candidate.corner
                and observation.confidence
                    == candidate.current_confidence
                and observation.frame_id
                    == visual_frame.frame_id
                and observation.timestamp
                    == visual_frame.timestamp
            )
        )

        if len(matching) != 1:

            raise ValueError(
                "Candidato sin observacion actual unica."
            )

        if not matching[0].passes_confidence:

            raise ValueError(
                "Observacion actual insuficiente."
            )

    def validate_initial_deal(
        self,
        game,
        visual_frame,
        tracker_result,
        *,
        hidden_confirmed,
        now=None,
    ):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor de juego invalido."
            )

        if game.state != GameState.INITIAL_DEAL:

            raise ValueError(
                "No existe reparto inicial activo."
            )

        if game.deal_progress != 0:

            raise ValueError(
                "El reparto oficial ya fue iniciado."
            )

        if hidden_confirmed is not True:

            raise ValueError(
                "Falta confirmar la carta oculta."
            )

        players = game.player_count

        if type(players) is not int or not 1 <= players <= 3:

            raise ValueError(
                "Cantidad de jugadores invalida."
            )

        if not isinstance(
            visual_frame,
            VisionFrame,
        ):

            raise ValueError(
                "Fotograma visual invalido."
            )

        if not isinstance(
            tracker_result,
            TrackerResult,
        ):

            raise ValueError(
                "Resultado temporal invalido."
            )

        if (
            tracker_result.frame_id
                != visual_frame.frame_id
            or tracker_result.timestamp
                != visual_frame.timestamp
        ):

            raise ValueError(
                "Vision y tracker no corresponden."
            )

        if now is None:

            now = monotonic()

        self._validate_time(
            visual_frame.timestamp,
            now,
        )

        names = tuple(
            f"PLAYER_{number}"
            for number in range(1, players + 1)
        )

        expected_zones = names + ("DEALER",)

        if (
            len(visual_frame.processed_zones)
                != len(expected_zones)
            or set(visual_frame.processed_zones)
                != set(expected_zones)
        ):

            raise ValueError(
                "Zonas procesadas incompatibles."
            )

        candidates = tracker_result.candidates

        expected_visible = players * 2 + 1

        if len(candidates) != expected_visible:

            raise ValueError(
                "Cantidad de candidatos incorrecta: "
                f"{len(candidates)}/{expected_visible}."
            )

        if len(visual_frame.observations) != expected_visible:

            raise ValueError(
                "Cantidad de observaciones ambigua."
            )

        ids = tuple(
            candidate.track_id
            for candidate in candidates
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

        for candidate in candidates:

            if candidate.zone not in expected_zones:

                raise ValueError(
                    "Candidato en zona inactiva."
                )

            self._validate_candidate(
                candidate,
                visual_frame,
            )

        labels = tuple(
            candidate.label
            for candidate in candidates
        )

        if len(set(labels)) != len(labels):

            raise ValueError(
                "Identidades de cartas duplicadas."
            )

        if not set(labels).issubset(
            game.public_unknown_cards
        ):

            raise ValueError(
                "Existe una carta previamente utilizada."
            )

        if game.remaining_count < expected_visible + 1:

            raise ValueError(
                "Cartas fisicas insuficientes."
            )

        hands = []

        for name in names:

            cards = tracker_result.candidates_for(
                name
            )

            if len(cards) != 2:

                raise ValueError(
                    f"{name} debe tener dos cartas."
                )

            # Reparto desde abajo hacia arriba.
            # Orden espacial determinista.
            ordered = tuple(
                sorted(
                    cards,
                    key=lambda card: (
                        -card.corner[1],
                        card.corner[0],
                        card.track_id,
                    ),
                )
            )

            hands.append(
                (name, ordered)
            )

        dealer_cards = tracker_result.candidates_for(
            "DEALER"
        )

        if len(dealer_cards) != 1:

            raise ValueError(
                "Se requiere una carta visible del dealer."
            )

        dealer = dealer_cards[0]

        x1, y1, x2, y2 = (
            self.visibility.visible_bounds
        )

        x, y = dealer.corner

        if not (
            x1 <= x < x2
            and y1 <= y < y2
        ):

            raise ValueError(
                "Dealer fuera de region visible."
            )

        return InitialDealPlan(
            round_number=game.round_number,
            player_count=players,
            frame_id=visual_frame.frame_id,
            timestamp=visual_frame.timestamp,
            player_hands=tuple(hands),
            dealer_visible=dealer,
            hidden_reserved=True,
            remaining_before=game.remaining_count,
            unknown_before=game.public_unknown_cards,
        )
