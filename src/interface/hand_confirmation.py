"""Confirmacion de manos oficiales para GAME-09."""

from dataclasses import dataclass
from enum import Enum

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent

from src.interface.keyboard_controller import (
    render_player,
    render_dealer,
)


class HandConfirmationStatus(str, Enum):

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"


@dataclass(frozen=True, slots=True)
class HandIdentity:

    round_number: int
    player: str
    cards: tuple


class HandConfirmationController:
    """Administra confirmaciones sin modificar el motor."""

    def __init__(self):

        self._game = None
        self._round_number = None
        self._confirmed = {}
        self._rejected = None

    def reset(self):

        self._game = None
        self._round_number = None
        self._confirmed.clear()
        self._rejected = None

    def _synchronize(self, game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor de juego invalido."
            )

        if (
            self._game is not game
            or self._round_number != game.round_number
        ):

            self.reset()

            self._game = game
            self._round_number = game.round_number

    def _identity(self, game, player):

        self._synchronize(game)

        snapshot = game.public_snapshot()

        if player not in snapshot["players"]:

            raise ValueError(
                "Jugador inexistente."
            )

        cards = tuple(
            snapshot["players"][player]["cards"]
        )

        if len(cards) < 2:

            raise ValueError(
                "Mano inicial incompleta."
            )

        return HandIdentity(
            round_number=game.round_number,
            player=player,
            cards=cards,
        )

    @property
    def blocked(self):

        return self._rejected is not None

    @property
    def rejected_hand(self):

        return self._rejected

    def pending_player(self, game):

        self._synchronize(game)

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            return None

        if self.blocked:

            return self._rejected.player

        snapshot = game.public_snapshot()

        # Las manos terminales iniciales tambien
        # deben verificarse.

        for name, data in snapshot["players"].items():

            if data["status"] == "BLACKJACK":

                if self.status(
                    game, name
                ) != HandConfirmationStatus.CONFIRMED:

                    return name

        if game.state == GameState.PLAYER_TURN:

            active = game.active_player

            if active is not None:

                if self.status(
                    game, active
                ) != HandConfirmationStatus.CONFIRMED:

                    return active

        return None

    def status(self, game, player):

        identity = self._identity(
            game, player
        )

        if self._rejected == identity:

            return HandConfirmationStatus.REJECTED

        if self._confirmed.get(player) == identity:

            return HandConfirmationStatus.CONFIRMED

        return HandConfirmationStatus.PENDING

    def confirm(self, game, player):

        self._synchronize(game)

        if self.blocked:

            raise ValueError(
                "Existe una mano incorrecta pendiente."
            )

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Confirmacion fuera de contexto."
            )

        identity = self._identity(
            game, player
        )

        if (
            self._confirmed.get(player)
            == identity
        ):

            return False

        if self.pending_player(game) != player:

            raise ValueError(
                "No corresponde confirmar este jugador."
            )

        self._confirmed[player] = identity

        return True

    def reject(self, game, player):

        self._synchronize(game)

        if self.blocked:

            raise ValueError(
                "Ya existe una discrepancia pendiente."
            )

        if self.pending_player(game) != player:

            raise ValueError(
                "No corresponde rechazar esta mano."
            )

        identity = self._identity(
            game, player
        )

        self._confirmed.pop(
            player, None
        )

        self._rejected = identity

    def reject_confirmed(
        self,
        game,
        player,
        *,
        rejected,
    ):

        """Revoca una confirmacion del jugador activo.

        La revocacion requiere rechazo explicito.

        No modifica cartas, baraja, turno ni historial.

        La sesion debe iniciar RecoveryController
        inmediatamente despues de esta operacion.
        """

        if rejected is not True:

            raise ValueError(
                "Se requiere rechazo explicito."
            )

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor de juego invalido."
            )

        # No sincronizar con un motor desconocido:
        # se perderian confirmaciones de la sesion.

        if game is not self._game:

            raise ValueError(
                "Motor distinto al vinculado."
            )

        if game.round_number != self._round_number:

            raise ValueError(
                "Ronda incompatible."
            )

        if self.blocked:

            raise ValueError(
                "Ya existe una discrepancia pendiente."
            )

        if game.state != GameState.PLAYER_TURN:

            raise ValueError(
                "Revocacion fuera del turno de jugadores."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya fue revelado."
            )

        if game.active_player != player:

            raise ValueError(
                "Solo puede rechazarse la mano activa."
            )

        if self.pending_player(game) is not None:

            raise ValueError(
                "Existe una confirmacion pendiente."
            )

        identity = self._identity(
            game,
            player,
        )

        if self._confirmed.get(player) != identity:

            raise ValueError(
                "La mano actual no esta confirmada."
            )

        snapshot = game.public_snapshot()

        if snapshot["players"][player]["status"] != "PLAYING":

            raise ValueError(
                "La mano activa no permite revocacion."
            )

        # Punto de revocacion:
        # no realizar cambios antes de validar.

        self._confirmed.pop(
            player,
            None,
        )

        self._rejected = identity

        return identity


    def reject_terminal(self, game, player):

        """Registra el rechazo de una mano terminal tras un HIT."""

        self._synchronize(game)

        if self.blocked:

            raise ValueError(
                "Ya existe una discrepancia pendiente."
            )

        if game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Rechazo terminal fuera de contexto."
            )

        if game.dealer_revealed:

            raise ValueError(
                "El dealer ya fue revelado."
            )

        identity = self._identity(
            game,
            player,
        )

        data = game.public_snapshot()["players"][player]

        if data["status"] not in (
            "BUST",
            "TWENTY_ONE",
            "CARD_LIMIT",
        ):

            raise ValueError(
                "La mano no es terminal."
            )

        if not 3 <= len(identity.cards) <= 4:

            raise ValueError(
                "Cantidad de cartas terminal incompatible."
            )

        previous = self._confirmed.get(player)

        if previous is None:

            raise ValueError(
                "No existe una mano anterior confirmada."
            )

        if (
            previous.round_number != identity.round_number
            or previous.player != player
            or previous.cards != identity.cards[:-1]
        ):

            raise ValueError(
                "La mano terminal no corresponde al ultimo HIT."
            )

        self._confirmed.pop(
            player,
            None,
        )

        self._rejected = identity

        return identity

    def accept_recovery(
        self,
        original_game,
        original_history,
        result,
        *,
        confirmed,
    ):

        """Adopta confirmaciones compatibles tras una recuperacion.

        La sesion debe entregar exclusivamente un RecoveryResult
        obtenido de RecoveryController.confirm() y adoptar juntos
        el motor y el historial despues de esta operacion.
        """

        from src.interface.recovery_controller import (
            RecoveryResult,
        )

        from src.interface.round_event_history import (
            RoundEventHistory,
        )

        from src.interface.round_reconstruction import (
            CardAuthority,
            RoundReconstruction,
        )

        from src.vision.recovery_context import (
            RecoveryOutcome,
        )

        if confirmed is not True:

            raise ValueError(
                "Se requiere confirmacion explicita."
            )

        if not isinstance(original_game, GameEngine):

            raise ValueError(
                "Motor original invalido."
            )

        if original_game is not self._game:

            raise ValueError(
                "Motor original distinto al vinculado."
            )

        if original_game.round_number != self._round_number:

            raise ValueError(
                "Ronda original incompatible."
            )

        if not self.blocked:

            raise ValueError(
                "No existe una mano rechazada."
            )

        if not isinstance(
            original_history,
            RoundEventHistory,
        ):

            raise ValueError(
                "Historial original invalido."
            )

        original_history.verify_current(
            original_game
        )

        if not isinstance(result, RecoveryResult):

            raise ValueError(
                "Resultado de recuperacion invalido."
            )

        updated = result.game

        updated_history = result.history

        preview = result.preview

        request = preview.request

        rejected = self._rejected

        if (
            request.round_number != rejected.round_number
            or request.recipient != rejected.player
            or request.official_cards != rejected.cards
        ):

            raise ValueError(
                "La recuperacion no corresponde a la mano rechazada."
            )

        if (
            request.remaining_before != original_game.remaining_count
            or request.unknown_before
                != original_game.public_unknown_cards
            or request.history_count != original_history.count
        ):

            raise ValueError(
                "La recuperacion pertenece a un estado obsoleto."
            )

        if not isinstance(updated, GameEngine):

            raise ValueError(
                "Motor recuperado invalido."
            )

        if not isinstance(
            updated_history,
            RoundEventHistory,
        ):

            raise ValueError(
                "Historial recuperado invalido."
            )

        updated_history.verify_current(updated)

        before = original_game.public_snapshot()

        after = updated.public_snapshot()

        if original_game.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Estado original incompatible."
            )

        if updated.state not in (
            GameState.PLAYER_TURN,
            GameState.DEALER_REVEAL,
        ):

            raise ValueError(
                "Estado recuperado incompatible."
            )

        if (
            original_game.dealer_revealed
            or updated.dealer_revealed
        ):

            raise ValueError(
                "Recuperacion posterior a revelacion no permitida."
            )

        if (
            updated.round_number != original_game.round_number
            or updated.player_count != original_game.player_count
            or before["deck"] != after["deck"]
            or before["dealer"] != after["dealer"]
            or updated_history.count != original_history.count
        ):

            raise ValueError(
                "La recuperacion altero datos protegidos."
            )

        player = rejected.player

        original_hand = before["players"][player]

        updated_hand = after["players"][player]

        if (
            tuple(original_hand["cards"]) != rejected.cards
            or preview.original_cards != rejected.cards
            or tuple(updated_hand["cards"]) != preview.proposed_cards
            or preview.original_total != original_hand["total"]
            or preview.proposed_total != updated_hand["total"]
            or preview.original_status != original_hand["status"]
            or preview.proposed_status != updated_hand["status"]
            or preview.original_state != original_game.state
            or preview.proposed_state != updated.state
            or preview.original_active_player
                != original_game.active_player
            or preview.proposed_active_player
                != updated.active_player
            or preview.remaining_count != updated.remaining_count
        ):

            raise ValueError(
                "Resultado recuperado distinto de la propuesta."
            )

        if preview.outcome == RecoveryOutcome.UNCHANGED:

            if (
                updated is not original_game
                or updated_history is not original_history
                or preview.correction is not None
                or preview.proposed_cards != rejected.cards
            ):

                raise ValueError(
                    "Recuperacion sin cambios inconsistente."
                )

        elif preview.outcome == RecoveryOutcome.CORRECTION:

            correction = preview.correction

            if correction is None:

                raise ValueError(
                    "Correccion inexistente."
                )

            if (
                updated is original_game
                or updated_history is original_history
                or correction.recipient != player
            ):

                raise ValueError(
                    "Correccion incompatible."
                )

            # Reconstruccion independiente para comprobar que
            # el resultado entregado sigue siendo el autorizado.

            verified = RoundReconstruction(
                authority=CardAuthority.CNN_ONLY,
            ).propose(
                original_game,
                original_history,
                correction,
            )

            if (
                verified.snapshot != after
                or verified.unknown_cards
                    != updated.public_unknown_cards
                or verified.history.records
                    != updated_history.records
            ):

                raise ValueError(
                    "La recuperacion no es reproducible."
                )

        else:

            raise ValueError(
                "Resultado de recuperacion desconocido."
            )

        # Construir las confirmaciones en una estructura nueva.
        # No modificar el controlador hasta terminar de validar.

        transferred = {}

        for name, data in before["players"].items():

            if name == player:

                continue

            old_cards = tuple(data["cards"])

            new_cards = tuple(
                after["players"][name]["cards"]
            )

            if old_cards != new_cards:

                raise ValueError(
                    "Otra mano fue modificada."
                )

            identity = HandIdentity(
                round_number=updated.round_number,
                player=name,
                cards=new_cards,
            )

            if self._confirmed.get(name) == identity:

                transferred[name] = identity

        # El jugador acepto explicitamente la mano recuperada.

        transferred[player] = HandIdentity(
            round_number=updated.round_number,
            player=player,
            cards=tuple(updated_hand["cards"]),
        )

        # Punto de adopcion de las confirmaciones.
        # No existen cambios previos si alguna validacion falla.

        self._game = updated

        self._round_number = updated.round_number

        self._confirmed = transferred

        self._rejected = None

        return tuple(transferred)


    def can_decide(self, game):

        self._synchronize(game)

        if self.blocked:

            return False

        if game.state != GameState.PLAYER_TURN:

            return False

        if game.active_player is None:

            return False

        if self.pending_player(game) is not None:

            return False

        return (
            self.status(
                game,
                game.active_player,
            )
            == HandConfirmationStatus.CONFIRMED
        )

    def decide(self, game, event):

        if event not in (
            GameEvent.HIT,
            GameEvent.STAND,
        ):

            raise ValueError(
                "Decision de jugador invalida."
            )

        if not self.can_decide(game):

            raise ValueError(
                "Primero debes confirmar la mano."
            )

        if event not in game.allowed_events:

            raise ValueError(
                "Decision no permitida por el motor."
            )

        game.dispatch(event)

    def render_confirmation(self, game):

        player = self.pending_player(game)

        if player is None:

            raise ValueError(
                "No existe una mano pendiente."
            )

        snapshot = game.public_snapshot()

        sections = [
            "=" * 60,
            "CONFIRMACION DE MANO",
            render_player(
                player,
                snapshot["players"][player],
                active=(
                    player == game.active_player
                ),
            ),
            render_dealer(
                snapshot["dealer"]
            ),
        ]

        if self.blocked:

            sections.extend([
                "MANO INCORRECTA.",
                "Avance bloqueado.",
                "Se requiere revisar la discrepancia.",
            ])

        else:

            sections.extend([
                "Es correcta tu mano?",
                "ESPACIO: Si | N: No",
            ])

        return "\n".join(sections)
