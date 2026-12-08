"""Validacion publica del reparto inicial para BlackJack V3."""

from collections import Counter
from dataclasses import dataclass
from enum import Enum
from math import dist

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState
from src.vision.card_context import CardContext
from src.vision.dealer_visibility import DealerVisibility
from src.vision.vision_adapter import VisionFrame
from src.vision.temporal_card_tracker import TrackerResult
from src.vision.automatic_card_gate import AutomaticCardGate


class PublicDealStatus(str, Enum):

    WAITING = "WAITING"
    MISMATCH = "MISMATCH"
    PUBLIC_READY = "PUBLIC_READY"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class PublicDealResult:

    status: PublicDealStatus
    frame_id: int
    timestamp: float
    context: tuple
    expected_count: int
    observed_count: int
    ready_count: int
    player_hands: tuple
    dealer_visible: str | None
    reason: str

    @property
    def ready(self):

        return self.status == PublicDealStatus.PUBLIC_READY

    @property
    def hidden_confirmed(self):

        # Este modulo nunca confirma una carta oculta.

        return False


class AutomaticInitialDeal:

    def __init__(self, visibility):

        if not isinstance(visibility, DealerVisibility):

            raise ValueError("DealerVisibility requerida.")

        self.visibility = visibility

        self.context = CardContext(visibility)

        self.gate = AutomaticCardGate()

        self._game = None

    def reset(self):

        self.gate.reset()

        self._game = None

    @staticmethod
    def signature(game):

        return (
            game.round_number,
            game.state.value,
            game.player_count,
            game.deal_progress,
            game.remaining_count,
            tuple(sorted(game.public_unknown_cards)),
        )

    def update(
        self,
        game,
        visual,
        tracker_result,
        *,
        now,
        blocked=False
    ):

        if not isinstance(game, GameEngine):

            self.reset()

            raise ValueError("GameEngine requerido.")

        if not isinstance(visual, VisionFrame):

            self.reset()

            raise ValueError("VisionFrame requerido.")

        if not isinstance(tracker_result, TrackerResult):

            self.reset()

            raise ValueError("TrackerResult requerido.")

        if self._game is not game:

            self.gate.reset()

            self._game = game

        signature = self.signature(game)

        expected_count = game.player_count * 2 + 1

        observed_count = len(visual.observations)

        ready_count = 0

        def finish(
            status,
            reason,
            player_hands=(),
            dealer_visible=None
        ):

            return PublicDealResult(
                status=status,
                frame_id=visual.frame_id,
                timestamp=visual.timestamp,
                context=signature,
                expected_count=expected_count,
                observed_count=observed_count,
                ready_count=ready_count,
                player_hands=player_hands,
                dealer_visible=dealer_visible,
                reason=reason,
            )

        if type(blocked) is not bool or blocked:

            self.gate.clear_evidence()

            return finish(
                PublicDealStatus.BLOCKED,
                "Sesion bloqueada"
            )

        if (
            game.state != GameState.INITIAL_DEAL
            or game.deal_progress != 0
            or not 1 <= game.player_count <= 3
        ):

            self.gate.clear_evidence()

            return finish(
                PublicDealStatus.BLOCKED,
                "Contexto de reparto incompatible"
            )

        players = tuple(
            f"PLAYER_{i}"
            for i in range(1, game.player_count + 1)
        )

        zones = players + ("DEALER",)

        if (
            set(visual.processed_zones) != set(zones)
            or len(visual.processed_zones) != len(zones)
            or any(
                obs.zone not in zones
                for obs in visual.observations
            )
        ):

            self.gate.clear_evidence()

            return finish(
                PublicDealStatus.BLOCKED,
                "Regiones visuales incompatibles"
            )

        if (
            visual.frame_id != tracker_result.frame_id
            or visual.timestamp != tracker_result.timestamp
        ):

            self.gate.clear_evidence()

            return finish(
                PublicDealStatus.BLOCKED,
                "Fotogramas inconsistentes"
            )

        try:

            self.context._validate_time(
                visual.timestamp,
                now
            )

        except ValueError as error:

            self.gate.clear_evidence()

            return finish(
                PublicDealStatus.BLOCKED,
                str(error)
            )

        # La CNN debe haber procesado solamente
        # la region visible del dealer.
        #
        # La restriccion real del recorte corresponde
        # al VisionAdapter y DealerVisibility.

        x1, y1, x2, y2 = self.visibility.visible_bounds

        for obs in visual.observations:

            if (
                obs.frame_id != visual.frame_id
                or obs.timestamp != visual.timestamp
            ):

                self.gate.clear_evidence()

                return finish(
                    PublicDealStatus.BLOCKED,
                    "Observacion de otro fotograma"
                )

            if not self.visibility.vision_config.zone(
                obs.zone
            ).contains(*obs.corner):

                self.gate.clear_evidence()

                return finish(
                    PublicDealStatus.BLOCKED,
                    "Observacion fuera de su region"
                )

            if obs.zone == "DEALER":

                x, y = obs.corner

                if not (
                    x1 <= x < x2
                    and y1 <= y < y2
                ):

                    self.gate.clear_evidence()

                    return finish(
                        PublicDealStatus.BLOCKED,
                        "Dealer fuera de region publica"
                    )

        automatic = self.gate.update(
            visual,
            tracker_result,
            context=signature,
            allowed_zones=zones,
            now=now,
        )

        ready_count = len(automatic.ready)

        labels = tuple(
            obs.label
            for obs in visual.observations
        )

        if len(labels) != len(set(labels)):

            return finish(
                PublicDealStatus.MISMATCH,
                "Identidades duplicadas"
            )

        if not set(labels).issubset(
            game.public_unknown_cards
        ):

            return finish(
                PublicDealStatus.MISMATCH,
                "Carta previamente utilizada"
            )

        counts = Counter(
            obs.zone
            for obs in visual.observations
        )

        required = {
            player: 2
            for player in players
        }

        required["DEALER"] = 1

        if any(
            counts[zone] > quantity
            for zone, quantity in required.items()
        ):

            return finish(
                PublicDealStatus.MISMATCH,
                "Exceso de cartas en una region"
            )

        observations = visual.observations

        for i, first in enumerate(observations):

            for second in observations[i + 1:]:

                if (
                    first.zone == second.zone
                    and dist(
                        first.corner,
                        second.corner
                    ) <= 15.0
                ):

                    return finish(
                        PublicDealStatus.MISMATCH,
                        "Posiciones ambiguas"
                    )

        if game.remaining_count < expected_count + 1:

            return finish(
                PublicDealStatus.BLOCKED,
                "Baraja insuficiente"
            )

        if any(
            counts[zone] != quantity
            for zone, quantity in required.items()
        ):

            return finish(
                PublicDealStatus.WAITING,
                "Reparto publico incompleto"
            )

        if ready_count != expected_count:

            return finish(
                PublicDealStatus.WAITING,
                "Esperando confianza y estabilidad"
            )

        ready_candidates = {
            item.track_id: item.candidate
            for item in automatic.ready
        }

        candidates = tracker_result.candidates

        if (
            len(candidates) != expected_count
            or len(ready_candidates) != expected_count
            or any(
                ready_candidates.get(candidate.track_id)
                != candidate
                for candidate in candidates
            )
        ):

            return finish(
                PublicDealStatus.WAITING,
                "Evidencia temporal inconsistente"
            )

        # Reutilizar el validador original exclusivamente
        # como comprobacion hipotetica de la parte publica.
        #
        # hidden_confirmed=True es una precondicion local
        # de CardContext, NO una confirmacion fisica.
        # El plan hipotetico nunca se publica ni se registra.

        try:

            hypothetical = self.context.validate_initial_deal(
                game,
                visual,
                tracker_result,
                hidden_confirmed=True,
                now=now,
            )

        except ValueError as error:

            return finish(
                PublicDealStatus.MISMATCH,
                str(error)
            )

        hands = tuple(
            (
                zone,
                tuple(card.label for card in cards)
            )
            for zone, cards in hypothetical.player_hands
        )

        return finish(
            PublicDealStatus.PUBLIC_READY,
            "Reparto publico listo; falta carta oculta",
            player_hands=hands,
            dealer_visible=hypothetical.dealer_visible.label,
        )
