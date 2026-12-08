"""Registro contextual de cartas adicionales GAME-09."""

from copy import deepcopy
from dataclasses import dataclass
from time import monotonic

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.additional_card_context import (
    AdditionalCardContext,
    AdditionalCardPlan,
)


@dataclass(frozen=True, slots=True)
class AdditionalCardResult:

    plan: AdditionalCardPlan
    total: int
    display_total: str
    status: str
    state: GameState
    active_player: str | None
    remaining_count: int

    @property
    def label(self):

        return self.plan.label

    @property
    def recipient(self):

        return self.plan.recipient

    @property
    def cards(self):

        return self.plan.resulting_cards


class AdditionalCardController:
    """Registra una carta adicional previamente validada."""

    def __init__(self, context):

        if not isinstance(
            context,
            AdditionalCardContext,
        ):

            raise ValueError(
                "Se requiere AdditionalCardContext."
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
                "Consumo de baraja incorrecto."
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

        if set(snapshot["players"]) != set(before["players"]):

            raise RuntimeError(
                "Cantidad de jugadores inconsistente."
            )

        player = snapshot["players"][plan.recipient]

        if tuple(player["cards"]) != plan.resulting_cards:

            raise RuntimeError(
                "Mano resultante incorrecta."
            )

        if player["count"] != request.card_number:

            raise RuntimeError(
                "Cantidad de cartas incorrecta."
            )

        for name, previous in before["players"].items():

            if name == plan.recipient:

                continue

            if (
                snapshot["players"][name]["cards"]
                != previous["cards"]
            ):

                raise RuntimeError(
                    f"Mano de otro jugador modificada: {name}"
                )

        if snapshot["dealer"]["cards"] != before["dealer"]["cards"]:

            raise RuntimeError(
                "Mano del dealer modificada."
            )

        if snapshot["dealer"]["revealed"]:

            raise RuntimeError(
                "Revelacion prematura del dealer."
            )

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
            GameState.ROUND_RESULTS,
        ):

            raise RuntimeError(
                "Estado posterior a HIT inesperado."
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

        if game.state != GameState.PLAYER_WAIT_CARD:

            raise ValueError(
                "No existe un HIT oficial pendiente."
            )

        if GameEvent.CARD_CONFIRMED not in game.allowed_events:

            raise ValueError(
                "Registro no permitido."
            )

        if now is None:

            now = monotonic()

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        plan = self.context.validate(
            game,
            visual,
            tracker_result,
            now=now,
        )

        # Simulacion previa sobre una copia independiente.

        trial = deepcopy(game)

        if trial is game:

            raise RuntimeError(
                "No se obtuvo una copia independiente."
            )

        if trial.public_snapshot() != before:

            raise RuntimeError(
                "Copia inicial inconsistente."
            )

        trial.dispatch(
            GameEvent.CARD_CONFIRMED,
            plan.label,
        )

        expected_snapshot = self._verify_result(
            trial,
            plan,
            before,
        )

        # Comprobar que el motor activo no cambio
        # durante la simulacion.

        if game.public_snapshot() != before:

            raise RuntimeError(
                "El motor activo cambio durante la validacion."
            )

        if game.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "La memoria de baraja cambio."
            )

        # Registro oficial de un unico evento.
        # Se conserva la identidad del motor activo.

        try:

            game.dispatch(
                GameEvent.CARD_CONFIRMED,
                plan.label,
            )

        finally:

            # No reutilizar evidencia despues de intentar
            # el registro oficial.

            self.context.reset()

        actual_snapshot = self._verify_result(
            game,
            plan,
            before,
        )

        if actual_snapshot != expected_snapshot:

            raise RuntimeError(
                "Resultado oficial distinto de la simulacion."
            )

        player = actual_snapshot["players"][plan.recipient]

        return AdditionalCardResult(
            plan=plan,
            total=player["total"],
            display_total=str(player["display_total"]),
            status=player["status"],
            state=game.state,
            active_player=game.active_player,
            remaining_count=game.remaining_count,
        )
