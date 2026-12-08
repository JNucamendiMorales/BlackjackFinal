"""Coordinacion del turno completo del dealer GAME-09."""

from copy import deepcopy

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.vision.dealer_visibility import (
    DealerVisibility,
    DealerVisibilityMode,
)

from src.vision.dealer_reveal_context import (
    DealerRevealContext,
)

from src.vision.dealer_additional_context import (
    DealerAdditionalContext,
)

from src.interface.dealer_reveal_controller import (
    DealerRevealController,
)

from src.interface.dealer_additional_controller import (
    DealerAdditionalController,
)


class DealerTurnController:

    """Coordina revelacion y cartas adicionales del dealer."""

    def __init__(self, visibility):

        if not isinstance(
            visibility,
            DealerVisibility,
        ):

            raise ValueError(
                "Se requiere DealerVisibility."
            )

        self.visibility = visibility

        self.reveal_context = DealerRevealContext(
            visibility
        )

        self.additional_context = DealerAdditionalContext(
            visibility.vision_config
        )

        self.reveal_controller = DealerRevealController(
            self.reveal_context
        )

        self.additional_controller = DealerAdditionalController(
            self.additional_context
        )

        self._authorized = False

        self._game = None

    @property
    def authorized(self):

        return self._authorized

    @property
    def reveal_request(self):

        return self.reveal_context.request

    @property
    def additional_request(self):

        return self.additional_context.request

    def reset(self):

        self.reveal_context.reset()

        self.additional_context.reset()

        self._authorized = False

        self._game = None

    def _validate_game(self, game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

    def _require_authorized(self, game):

        self._validate_game(game)

        if not self._authorized:

            raise ValueError(
                "Turno del dealer no autorizado."
            )

        if game is not self._game:

            raise ValueError(
                "Motor distinto al autorizado."
            )

    def visibility_mode(self, game):

        self._validate_game(game)

        if self._authorized:

            self._require_authorized(game)

        if game.state == GameState.INITIAL_DEAL:

            if self._authorized:

                raise ValueError(
                    "Autorizacion anterior activa."
                )

            return DealerVisibilityMode.VISIBLE_ONLY

        if not self._authorized:

            return DealerVisibilityMode.EXCLUDED

        if game.state not in (
            GameState.DEALER_REVEAL,
            GameState.DEALER_TURN,
            GameState.DEALER_WAIT_CARD,
            GameState.ROUND_RESULTS,
        ):

            raise ValueError(
                "Estado incompatible con turno del dealer."
            )

        return DealerVisibilityMode.FULL

    def authorize_reveal(
        self,
        game,
        visual,
        *,
        authorized,
        players_confirmed,
        now=None,
    ):

        self._validate_game(game)

        if self._authorized:

            raise ValueError(
                "El turno del dealer ya fue autorizado."
            )

        if authorized is not True:

            raise ValueError(
                "Falta autorizar revelacion."
            )

        if players_confirmed is not True:

            raise ValueError(
                "Faltan confirmaciones de jugadores."
            )

        if game.active_player is not None:

            raise ValueError(
                "Todavia existe un jugador activo."
            )

        request = self.reveal_context.begin(
            game,
            visual,
            authorized=True,
            now=now,
        )

        self._authorized = True

        self._game = game

        return request

    def validate_reveal(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):

        self._require_authorized(game)

        return self.reveal_context.validate(
            game,
            visual,
            result,
            now=now,
        )

    def register_reveal(
        self,
        game,
        visual,
        result,
        *,
        confirmed,
        now=None,
    ):

        self._require_authorized(game)

        transaction = self.reveal_controller.register(
            game,
            visual,
            result,
            confirmed=confirmed,
            now=now,
        )

        self._game = transaction.game

        return transaction

    def evaluate_dealer(self, game):

        """Evalua las reglas oficiales sin consumir otra carta."""

        self._require_authorized(game)

        if game.state != GameState.DEALER_TURN:

            raise ValueError(
                "No existe evaluacion pendiente."
            )

        if not game.dealer_revealed:

            raise ValueError(
                "El dealer no fue revelado."
            )

        if GameEvent.CONTINUE not in game.allowed_events:

            raise ValueError(
                "Evaluacion oficial no permitida."
            )

        before = game.public_snapshot()

        unknown_before = game.public_unknown_cards

        trial = deepcopy(game)

        if (
            trial is game
            or trial.public_snapshot() != before
            or trial.public_unknown_cards != unknown_before
        ):

            raise RuntimeError(
                "Copia inicial inconsistente."
            )

        trial.dispatch(GameEvent.CONTINUE)

        after = trial.public_snapshot()

        if trial.state not in (
            GameState.DEALER_WAIT_CARD,
            GameState.ROUND_RESULTS,
        ):

            raise RuntimeError(
                "Estado posterior inesperado."
            )

        if trial.round_number != game.round_number:

            raise RuntimeError(
                "La ronda fue modificada."
            )

        if not trial.dealer_revealed:

            raise RuntimeError(
                "El dealer dejo de estar revelado."
            )

        if trial.active_player is not None:

            raise RuntimeError(
                "Jugador activo inesperado."
            )

        if after["players"] != before["players"]:

            raise RuntimeError(
                "Manos de jugadores modificadas."
            )

        if after["dealer"]["cards"] != before["dealer"]["cards"]:

            raise RuntimeError(
                "La evaluacion modifico las cartas."
            )

        if after["deck"] != before["deck"]:

            raise RuntimeError(
                "La evaluacion modifico la baraja."
            )

        if trial.public_unknown_cards != unknown_before:

            raise RuntimeError(
                "Memoria publica modificada."
            )

        if trial.state == GameState.DEALER_WAIT_CARD:

            if (
                trial.expected_recipient != "DEALER"
                or trial.expected_card_number != 3
                or GameEvent.CARD_CONFIRMED
                    not in trial.allowed_events
            ):

                raise RuntimeError(
                    "Solicitud inicial del dealer invalida."
                )

        elif not after["results"]:

            raise RuntimeError(
                "No existen resultados oficiales."
            )

        if (
            game.public_snapshot() != before
            or game.public_unknown_cards != unknown_before
        ):

            raise RuntimeError(
                "Motor original modificado."
            )

        self._game = trial

        return trial

    def begin_additional(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):

        self._require_authorized(game)

        return self.additional_context.begin(
            game,
            visual,
            result,
            now=now,
        )

    def validate_additional(
        self,
        game,
        visual,
        result,
        *,
        now=None,
    ):

        self._require_authorized(game)

        return self.additional_context.validate(
            game,
            visual,
            result,
            now=now,
        )

    def register_additional(
        self,
        game,
        visual,
        result,
        *,
        confirmed,
        now=None,
    ):

        self._require_authorized(game)

        transaction = self.additional_controller.register(
            game,
            visual,
            result,
            confirmed=confirmed,
            now=now,
        )

        self._game = transaction.game

        return transaction
