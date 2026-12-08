"""Registro oficial de cartas adicionales del dealer GAME-09."""

from copy import deepcopy
from dataclasses import dataclass

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.dealer_additional_context import (
    DealerAdditionalContext,
    DealerAdditionalPlan,
)


@dataclass(frozen=True, slots=True)
class DealerAdditionalResult:

    game: GameEngine
    plan: DealerAdditionalPlan

    @property
    def snapshot(self):

        return self.game.public_snapshot()

    @property
    def label(self):

        return self.plan.label

    @property
    def cards(self):

        return self.plan.resulting_cards

    @property
    def total(self):

        return self.snapshot["dealer"]["total"]

    @property
    def status(self):

        return self.snapshot["dealer"]["status"]

    @property
    def remaining_count(self):

        return self.game.remaining_count

    @property
    def needs_card(self):

        return self.game.state == GameState.DEALER_WAIT_CARD

    @property
    def finished(self):

        return self.game.state == GameState.ROUND_RESULTS


class DealerAdditionalController:

    """Registra una carta adicional mediante una copia independiente."""

    def __init__(self, context):

        if not isinstance(
            context,
            DealerAdditionalContext,
        ):

            raise ValueError(
                "Se requiere DealerAdditionalContext."
            )

        self.context = context

    def _verify_result(
        self,
        game,
        plan,
        before,
    ):

        request = plan.request

        if game.round_number != request.round_number:

            raise RuntimeError(
                "Numero de ronda inconsistente."
            )

        if game.remaining_count != request.remaining_before - 1:

            raise RuntimeError(
                "Consumo incorrecto de baraja."
            )

        expected_unknown = (
            request.unknown_before
            - frozenset((plan.label,))
        )

        if game.public_unknown_cards != expected_unknown:

            raise RuntimeError(
                "Memoria publica inconsistente."
            )

        if not game.dealer_revealed:

            raise RuntimeError(
                "El dealer debe permanecer revelado."
            )

        if game.active_player is not None:

            raise RuntimeError(
                "Existe un jugador activo inesperado."
            )

        snapshot = game.public_snapshot()

        if snapshot["players"] != before["players"]:

            raise RuntimeError(
                "Las manos de jugadores fueron modificadas."
            )

        dealer = snapshot["dealer"]

        if tuple(dealer["cards"]) != plan.resulting_cards:

            raise RuntimeError(
                "Mano del dealer incorrecta."
            )

        if dealer["count"] != request.card_number:

            raise RuntimeError(
                "Cantidad de cartas incorrecta."
            )

        if dealer["revealed"] is not True:

            raise RuntimeError(
                "Revelacion publica inconsistente."
            )

        previous_deck = before["deck"]
        current_deck = snapshot["deck"]

        expected_deck = {
            "total_cards": previous_deck["total_cards"],
            "used_count": previous_deck["used_count"] + 1,
            "remaining_count": previous_deck["remaining_count"] - 1,
            "unknown_count": previous_deck["unknown_count"] - 1,
        }

        for key, expected_value in expected_deck.items():

            if current_deck[key] != expected_value:

                raise RuntimeError(
                    f"Conteo de baraja incorrecto: {key}"
                )

        if game.state == GameState.DEALER_WAIT_CARD:

            if request.card_number >= 5:

                raise RuntimeError(
                    "Limite del dealer superado."
                )

            if game.expected_recipient != "DEALER":

                raise RuntimeError(
                    "Destinatario siguiente incorrecto."
                )

            if (
                game.expected_card_number
                != request.card_number + 1
            ):

                raise RuntimeError(
                    "Numero de carta siguiente incorrecto."
                )

            if (
                GameEvent.CARD_CONFIRMED
                not in game.allowed_events
            ):

                raise RuntimeError(
                    "Siguiente registro no permitido."
                )

        elif game.state == GameState.ROUND_RESULTS:

            if not snapshot["results"]:

                raise RuntimeError(
                    "No existen resultados oficiales."
                )

        else:

            raise RuntimeError(
                "Estado posterior al registro incorrecto."
            )

        return snapshot

    def register(
        self,
        game,
        visual,
        tracker_result,
        *,
        confirmed,
        now=None,
    ):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if confirmed is not True:

            raise ValueError(
                "Falta confirmar la carta adicional."
            )

        if game.state != GameState.DEALER_WAIT_CARD:

            raise ValueError(
                "No existe carta adicional pendiente."
            )

        if not game.dealer_revealed:

            raise ValueError(
                "El dealer no ha sido revelado."
            )

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        plan = self.context.validate(
            game,
            visual,
            tracker_result,
            now=now,
        )

        # Registro sobre una copia independiente.

        trial = deepcopy(game)

        if trial is game:

            raise RuntimeError(
                "No se obtuvo una copia independiente."
            )

        if trial.public_snapshot() != before:

            raise RuntimeError(
                "Copia inicial inconsistente."
            )

        if trial.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "Copia de baraja inconsistente."
            )

        if (
            GameEvent.CARD_CONFIRMED
            not in trial.allowed_events
        ):

            raise RuntimeError(
                "Registro oficial no permitido."
            )

        trial.dispatch(
            GameEvent.CARD_CONFIRMED,
            plan.label,
        )

        self._verify_result(
            trial,
            plan,
            before,
        )

        # Comprobar que el motor original sigue intacto.

        if game.public_snapshot() != before:

            raise RuntimeError(
                "El motor original fue modificado."
            )

        if game.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "La baraja original fue modificada."
            )

        result = DealerAdditionalResult(
            game=trial,
            plan=plan,
        )

        self.context.reset()

        return result
