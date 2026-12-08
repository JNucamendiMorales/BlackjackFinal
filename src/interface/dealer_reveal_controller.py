"""Registro oficial de la revelacion del dealer GAME-09."""

from copy import deepcopy
from dataclasses import dataclass

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.dealer_reveal_context import (
    DealerRevealContext,
    DealerRevealPlan,
)


@dataclass(frozen=True, slots=True)
class DealerRevealResult:

    game: GameEngine
    plan: DealerRevealPlan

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


class DealerRevealController:
    """Registra la identidad reservada sin consumir otra carta."""

    def __init__(self, context):

        if not isinstance(
            context,
            DealerRevealContext,
        ):

            raise ValueError(
                "Se requiere DealerRevealContext."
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

        if game.state != GameState.DEALER_TURN:

            raise RuntimeError(
                "Estado posterior a revelacion incorrecto."
            )

        if not game.dealer_revealed:

            raise RuntimeError(
                "El dealer no fue revelado."
            )

        if game.remaining_count != request.remaining_before:

            raise RuntimeError(
                "La revelacion consumio otra carta."
            )

        expected_unknown = (
            request.unknown_before
            - frozenset((plan.label,))
        )

        if game.public_unknown_cards != expected_unknown:

            raise RuntimeError(
                "Memoria publica inconsistente."
            )

        snapshot = game.public_snapshot()

        if snapshot["players"] != before["players"]:

            raise RuntimeError(
                "Las manos de jugadores fueron modificadas."
            )

        dealer = snapshot["dealer"]

        if tuple(dealer["cards"]) != plan.resulting_cards:

            raise RuntimeError(
                "Identidades del dealer incorrectas."
            )

        if dealer["count"] != 2:

            raise RuntimeError(
                "Cantidad de cartas del dealer incorrecta."
            )

        if dealer["revealed"] is not True:

            raise RuntimeError(
                "Revelacion publica incorrecta."
            )

        for key in (
            "total_cards",
            "used_count",
            "remaining_count",
        ):

            if (
                snapshot["deck"][key]
                != before["deck"][key]
            ):

                raise RuntimeError(
                    f"Conteo fisico modificado: {key}"
                )

        if (
            snapshot["deck"]["unknown_count"]
            != before["deck"]["unknown_count"] - 1
        ):

            raise RuntimeError(
                "Conteo de identidades incorrecto."
            )

        if game.active_player is not None:

            raise RuntimeError(
                "Existe un jugador activo inesperado."
            )

        if GameEvent.CONTINUE not in game.allowed_events:

            raise RuntimeError(
                "No se puede evaluar el turno del dealer."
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
        """Devuelve un motor actualizado tras una revelacion valida."""

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if confirmed is not True:

            raise ValueError(
                "Falta confirmar la identidad revelada."
            )

        if game.state != GameState.DEALER_REVEAL:

            raise ValueError(
                "No existe revelacion oficial pendiente."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya fue revelado."
            )

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        plan = self.context.validate(
            game,
            visual,
            tracker_result,
            now=now,
        )

        # Trabajar exclusivamente sobre una copia.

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
            GameEvent.HIDDEN_CARD_REVEALED
            not in trial.allowed_events
        ):

            raise RuntimeError(
                "Revelacion no permitida."
            )

        trial.dispatch(
            GameEvent.HIDDEN_CARD_REVEALED,
            plan.label,
        )

        self._verify_result(
            trial,
            plan,
            before,
        )

        # El motor original debe continuar intacto.

        if game.public_snapshot() != before:

            raise RuntimeError(
                "El motor original fue modificado."
            )

        if game.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "La baraja original fue modificada."
            )

        result = DealerRevealResult(
            game=trial,
            plan=plan,
        )

        # Invalidar la autorizacion consumida.

        self.context.reset()

        return result
