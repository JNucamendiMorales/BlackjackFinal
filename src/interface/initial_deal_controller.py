"""Registro seguro del reparto inicial para GAME-09."""

from copy import deepcopy
from dataclasses import dataclass

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.card_context import (
    CardContext,
    InitialDealPlan,
)


@dataclass(frozen=True, slots=True)
class InitialDealResult:
    """Resultado de una transaccion de reparto exitosa."""

    game: GameEngine
    plan: InitialDealPlan

    @property
    def snapshot(self):

        return self.game.public_snapshot()


class InitialDealController:
    """Integra el reparto visual con el motor oficial."""

    def __init__(self, context):

        if not isinstance(context, CardContext):

            raise ValueError(
                "Se requiere CardContext."
            )

        self.context = context

    def _dispatch_visible(
        self,
        game,
        recipient,
        number,
        label,
    ):

        if game.state != GameState.INITIAL_DEAL:

            raise RuntimeError(
                "Estado inesperado durante reparto."
            )

        if game.expected_recipient != recipient:

            raise RuntimeError(
                "Destinatario oficial inconsistente."
            )

        if game.expected_card_number != number:

            raise RuntimeError(
                "Numero de carta inconsistente."
            )

        if game.expected_hidden:

            raise RuntimeError(
                "No se permite identificar carta oculta."
            )

        if GameEvent.CARD_CONFIRMED not in game.allowed_events:

            raise RuntimeError(
                "Registro visible no permitido."
            )

        game.dispatch(
            GameEvent.CARD_CONFIRMED,
            label,
        )

    def _reserve_hidden(self, game):

        if game.state != GameState.INITIAL_DEAL:

            raise RuntimeError(
                "Estado incorrecto para reserva."
            )

        if game.expected_recipient != "DEALER":

            raise RuntimeError(
                "La reserva corresponde al dealer."
            )

        if game.expected_card_number != 2:

            raise RuntimeError(
                "Numero de carta oculta incorrecto."
            )

        if not game.expected_hidden:

            raise RuntimeError(
                "El motor no espera carta oculta."
            )

        if GameEvent.HIDDEN_CARD_RESERVED not in game.allowed_events:

            raise RuntimeError(
                "Reserva no permitida."
            )

        game.dispatch(
            GameEvent.HIDDEN_CARD_RESERVED
        )

    def _apply_plan(self, game, plan):

        for index in range(2):

            for recipient, cards in plan.player_hands:

                card = cards[index]

                self._dispatch_visible(
                    game,
                    recipient,
                    index + 1,
                    card.label,
                )

            if index == 0:

                self._dispatch_visible(
                    game,
                    "DEALER",
                    1,
                    plan.dealer_visible.label,
                )

            else:

                self._reserve_hidden(game)

    def _verify_result(self, game, plan):

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise RuntimeError(
                "Estado final de reparto incorrecto."
            )

        if game.round_number != plan.round_number:

            raise RuntimeError(
                "Numero de ronda inconsistente."
            )

        if game.player_count != plan.player_count:

            raise RuntimeError(
                "Cantidad de jugadores inconsistente."
            )

        if game.deal_progress != game.deal_total:

            raise RuntimeError(
                "Reparto oficial incompleto."
            )

        if game.deal_total != plan.physical_count:

            raise RuntimeError(
                "Cantidad fisica inconsistente."
            )

        expected_remaining = (
            plan.remaining_before
            - plan.physical_count
        )

        if game.remaining_count != expected_remaining:

            raise RuntimeError(
                "Consumo de baraja incorrecto."
            )

        expected_unknown = (
            plan.unknown_before
            - frozenset(plan.labels)
        )

        if game.public_unknown_cards != expected_unknown:

            raise RuntimeError(
                "Memoria publica inconsistente."
            )

        snapshot = game.public_snapshot()

        expected_players = {
            recipient
            for recipient, _ in plan.player_hands
        }

        if set(snapshot["players"]) != expected_players:

            raise RuntimeError(
                "Jugadores oficiales inconsistentes."
            )

        for recipient, cards in plan.player_hands:

            expected_cards = tuple(
                card.label
                for card in cards
            )

            actual_cards = tuple(
                snapshot["players"][recipient]["cards"]
            )

            if actual_cards != expected_cards:

                raise RuntimeError(
                    f"Mano oficial inconsistente: {recipient}"
                )

        expected_dealer = (
            plan.dealer_visible.label,
            "??",
        )

        if snapshot["dealer"]["cards"] != expected_dealer:

            raise RuntimeError(
                "Mano publica del dealer inconsistente."
            )

        if snapshot["dealer"]["revealed"]:

            raise RuntimeError(
                "Revelacion prematura del dealer."
            )

    def register_initial_deal(
        self,
        game,
        visual_frame,
        tracker_result,
        *,
        hidden_confirmed,
        now=None,
    ):
        """Devuelve un motor actualizado sin modificar el original."""

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        # La evidencia se valida antes de registrar cartas.

        plan = self.context.validate_initial_deal(
            game,
            visual_frame,
            tracker_result,
            hidden_confirmed=hidden_confirmed,
            now=now,
        )

        # Transaccion sobre copia independiente.

        trial = deepcopy(game)

        if trial is game:

            raise RuntimeError(
                "No se obtuvo copia independiente."
            )

        if trial.public_snapshot() != before:

            raise RuntimeError(
                "Copia inicial inconsistente."
            )

        if trial.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "Memoria inicial inconsistente."
            )

        self._apply_plan(
            trial,
            plan,
        )

        self._verify_result(
            trial,
            plan,
        )

        # Confirmar que el motor original no cambio.

        if game.public_snapshot() != before:

            raise RuntimeError(
                "El motor original fue modificado."
            )

        if game.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "La memoria original fue modificada."
            )

        return InitialDealResult(
            game=trial,
            plan=plan,
        )
