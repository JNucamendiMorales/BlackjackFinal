"""Autorizacion del reparto automatico por sesion V3."""

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState

from src.interface.session_controller import (
    SessionController,
)

from src.interface.automatic_initial_deal_controller import (
    AutomaticInitialDealController,
    AutomaticDealResult,
    AutomaticDealState,
)


class AutomaticDealSessionGuard:

    def __init__(self, session, visibility):

        if not isinstance(session, SessionController):

            raise ValueError(
                "SessionController requerido."
            )

        self._session = session

        self._controller = (
            AutomaticInitialDealController(
                visibility
            )
        )

        self._authorized_game = None

        self._authorized_signature = None

        self._authorized_round = 0

        self._authorized_cycle = None

        self._issued = False

        self._fatal = None

    @property
    def hidden_bounds(self):

        return self._controller.hidden_bounds

    @staticmethod
    def signature(game):

        return (
            game.round_number,
            game.player_count,
            game.state,
            game.deal_progress,
            game.remaining_count,
            game.public_unknown_cards,
        )

    def validate_session(self, game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "GameEngine invalido."
            )

        if game.state != GameState.INITIAL_DEAL:

            raise ValueError(
                "Motor fuera del reparto inicial."
            )

        if game.deal_progress != 0:

            raise ValueError(
                "Reparto parcialmente iniciado."
            )

        if not 1 <= game.player_count <= 3:

            raise ValueError(
                "Cantidad de jugadores invalida."
            )

        if game.round_number != (
            self._session.completed_rounds + 1
        ):

            raise ValueError(
                "Ronda incompatible con sesion."
            )

        if len(game.public_unknown_cards) != (
            game.remaining_count
        ):

            raise ValueError(
                "Memoria inicial inconsistente."
            )

        archives = self._session.archives

        cycle = self._session.deck_cycle

        if len(archives) != (
            self._session.completed_rounds
        ):

            raise ValueError(
                "Archivo de sesion inconsistente."
            )

        if not archives:

            if (
                cycle != 1
                or game.round_number != 1
                or game.remaining_count != 52
            ):

                raise ValueError(
                    "Estado inicial de sesion invalido."
                )

            return

        last = archives[-1]

        if last.round_number != (
            game.round_number - 1
        ):

            raise ValueError(
                "Secuencia de rondas invalida."
            )

        if cycle == last.deck_cycle:

            if (
                game.remaining_count
                != last.remaining_count
                or game.public_unknown_cards
                != last.unknown_cards
            ):

                raise ValueError(
                    "Memoria distinta a ronda archivada."
                )

        elif cycle == last.deck_cycle + 1:

            if (
                game.remaining_count != 52
                or len(game.public_unknown_cards) != 52
            ):

                raise ValueError(
                    "Nuevo ciclo sin baraja completa."
                )

        else:

            raise ValueError(
                "Ciclo de baraja inconsistente."
            )

    def authorize(self, game):

        """Invocado por el propietario de la sesion,
        tras una transicion oficial de inicio de ronda.
        """

        if self._fatal is not None:

            raise RuntimeError(
                "Sesion bloqueada por fallo fatal."
            )

        self.validate_session(game)

        if game.round_number <= self._authorized_round:

            raise ValueError(
                "Ronda ya autorizada o antigua."
            )

        if (
            self._authorized_round > 0
            and not self._issued
        ):

            raise ValueError(
                "Autorizacion anterior sin completar."
            )

        self._controller.reset()

        self._authorized_game = game

        self._authorized_signature = (
            self.signature(game)
        )

        self._authorized_round = (
            game.round_number
        )

        self._authorized_cycle = (
            self._session.deck_cycle
        )

        self._issued = False

    def reset(self):

        # Reiniciar evidencia no permite autorizar
        # nuevamente una ronda ni eliminar fallos fatales.

        self._controller.reset()

    def update(
        self,
        game,
        frame,
        visual,
        tracker_result,
        *,
        now,
        blocked=False
    ):

        def reject(reason, fatal=False):

            self._controller.reset()

            return AutomaticDealResult(
                state=(
                    AutomaticDealState.ERROR
                    if fatal
                    else AutomaticDealState.BLOCKED
                ),
                frame_id=getattr(
                    visual, "frame_id", -1
                ),
                timestamp=getattr(
                    visual, "timestamp", 0.0
                ),
                public=None,
                hidden=None,
                transaction=None,
                history=None,
                reason=reason,
            )

        if self._fatal is not None:

            return reject(
                self._fatal,
                fatal=True
            )

        if self._authorized_game is None:

            return reject(
                "No existe motor autorizado."
            )

        if game is not self._authorized_game:

            return reject(
                "Motor ajeno a la autorizacion vigente."
            )

        if self._issued:

            return reject(
                "Reparto ya emitido para esta ronda."
            )

        if self.signature(game) != (
            self._authorized_signature
        ):

            return reject(
                "Estado autorizado modificado."
            )

        if self._session.deck_cycle != (
            self._authorized_cycle
        ):

            return reject(
                "Ciclo autorizado modificado."
            )

        try:

            self.validate_session(game)

        except ValueError as error:

            return reject(str(error))

        result = self._controller.update(
            game,
            frame,
            visual,
            tracker_result,
            now=now,
            blocked=blocked,
        )

        if result.state == AutomaticDealState.ERROR:

            self._fatal = result.reason

            return result

        if result.registered:

            self._issued = True

        return result
