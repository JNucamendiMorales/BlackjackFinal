"""Historial de eventos oficiales de una ronda GAME-09."""

from copy import deepcopy
from dataclasses import dataclass

from src.blackjack.game_engine import GameEngine
from src.blackjack.states import GameState, GameEvent
from src.blackjack.cards import normalize_card


SUPPORTED_EVENTS = frozenset({

    GameEvent.CARD_CONFIRMED,

    GameEvent.HIDDEN_CARD_RESERVED,

    GameEvent.HIDDEN_CARD_REVEALED,

    GameEvent.HIT,

    GameEvent.STAND,

    GameEvent.CONTINUE,

})


@dataclass(frozen=True, slots=True)
class RoundEventRecord:

    """Registro inmutable de un evento oficial."""

    sequence: int

    round_number: int

    event: GameEvent

    payload: str | None

    recipient: str | None

    card_number: int | None

    state_before: GameState

    state_after: GameState

    remaining_before: int

    remaining_after: int


class RoundEventHistory:

    """Conserva una referencia inicial y eventos de una ronda."""

    def __init__(self, game):

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if game.state != GameState.INITIAL_DEAL:

            raise ValueError(
                "El historial debe comenzar antes del reparto."
            )

        if game.deal_progress != 0:

            raise ValueError(
                "El reparto inicial ya comenzo."
            )

        self._checkpoint = deepcopy(game)

        if self._checkpoint is game:

            raise RuntimeError(
                "No se obtuvo una copia independiente."
            )

        self._round_number = game.round_number

        self._records = []

        self._snapshot = game.public_snapshot()

        self._unknown = game.public_unknown_cards

        if (
            self._checkpoint.public_snapshot()
            != self._snapshot
            or self._checkpoint.public_unknown_cards
            != self._unknown
        ):

            raise RuntimeError(
                "Checkpoint inicial inconsistente."
            )

    @property
    def round_number(self):

        return self._round_number

    @property
    def records(self):

        return tuple(self._records)

    @property
    def count(self):

        return len(self._records)

    def checkpoint_copy(self):

        """Devuelve una copia independiente del checkpoint."""

        return deepcopy(self._checkpoint)

    @staticmethod
    def _validate_event(event, payload):

        if not isinstance(event, GameEvent):

            raise ValueError(
                "Evento oficial invalido."
            )

        if event not in SUPPORTED_EVENTS:

            raise ValueError(
                "Evento no soportado por el historial."
            )

        if event in (
            GameEvent.CARD_CONFIRMED,
            GameEvent.HIDDEN_CARD_REVEALED,
        ):

            return normalize_card(payload)

        if payload is not None:

            raise ValueError(
                "Este evento no recibe datos adicionales."
            )

        return None

    @staticmethod
    def _recipient(game, event):

        if event in (
            GameEvent.CARD_CONFIRMED,
            GameEvent.HIDDEN_CARD_RESERVED,
            GameEvent.HIDDEN_CARD_REVEALED,
        ):

            return (
                game.expected_recipient,
                game.expected_card_number,
            )

        if event in (
            GameEvent.HIT,
            GameEvent.STAND,
        ):

            return (
                game.active_player,
                None,
            )

        if event == GameEvent.CONTINUE:

            return (
                "DEALER",
                None,
            )

        raise ValueError(
            "Evento sin contexto reconocido."
        )

    def verify_current(self, game):

        """Comprueba que el motor coincide con el historial."""

        if not isinstance(game, GameEngine):

            raise ValueError(
                "Motor oficial invalido."
            )

        if game.round_number != self._round_number:

            raise ValueError(
                "El motor pertenece a otra ronda."
            )

        if game.public_snapshot() != self._snapshot:

            raise ValueError(
                "El estado oficial no coincide con el historial."
            )

        if game.public_unknown_cards != self._unknown:

            raise ValueError(
                "La memoria publica no coincide con el historial."
            )

        return True

    def reconstruct(self):

        """Reproduce exactamente los eventos registrados."""

        game = self.checkpoint_copy()

        for record in self._records:

            if record.round_number != game.round_number:

                raise RuntimeError(
                    "Numero de ronda inconsistente."
                )

            if game.state != record.state_before:

                raise RuntimeError(
                    "Estado anterior inconsistente."
                )

            recipient, number = self._recipient(
                game,
                record.event,
            )

            if (
                recipient != record.recipient
                or number != record.card_number
            ):

                raise RuntimeError(
                    "Destinatario historico inconsistente."
                )

            if game.remaining_count != record.remaining_before:

                raise RuntimeError(
                    "Baraja anterior inconsistente."
                )

            game.dispatch(
                record.event,
                record.payload,
            )

            if game.state != record.state_after:

                raise RuntimeError(
                    "Estado posterior inconsistente."
                )

            if game.remaining_count != record.remaining_after:

                raise RuntimeError(
                    "Baraja posterior inconsistente."
                )

        self.verify_current(game)

        return game

    def append(self, before, after, event, payload=None):

        """Registra un evento ya validado por el motor.

        No modifica ninguna de las dos instancias recibidas.
        """

        self.verify_current(before)

        if not isinstance(after, GameEngine):

            raise ValueError(
                "Motor posterior invalido."
            )

        if after.round_number != self._round_number:

            raise ValueError(
                "El evento pertenece a otra ronda."
            )

        normalized = self._validate_event(
            event,
            payload,
        )

        if event not in before.allowed_events:

            raise ValueError(
                "Evento incompatible con el estado anterior."
            )

        if before.state == GameState.ROUND_RESULTS:

            raise ValueError(
                "La ronda ya finalizo."
            )

        if (
            event == GameEvent.CONTINUE
            and before.state != GameState.DEALER_TURN
        ):

            raise ValueError(
                "CONTINUE fuera del turno del dealer."
            )

        if (
            event == GameEvent.CARD_CONFIRMED
            and before.expected_hidden
        ):

            raise ValueError(
                "La carta oculta debe reservarse sin identidad."
            )

        recipient, number = self._recipient(
            before,
            event,
        )

        if recipient is None:

            raise ValueError(
                "Evento sin destinatario oficial."
            )

        trial = deepcopy(before)

        if trial is before:

            raise RuntimeError(
                "No se obtuvo una copia independiente."
            )

        trial.dispatch(
            event,
            normalized,
        )

        after_snapshot = after.public_snapshot()

        after_unknown = after.public_unknown_cards

        if trial.public_snapshot() != after_snapshot:

            raise ValueError(
                "El resultado no coincide con el evento declarado."
            )

        if trial.public_unknown_cards != after_unknown:

            raise ValueError(
                "La memoria posterior no coincide."
            )

        expected_consumption = (
            1
            if event in (
                GameEvent.CARD_CONFIRMED,
                GameEvent.HIDDEN_CARD_RESERVED,
            )
            else 0
        )

        if (
            before.remaining_count - after.remaining_count
            != expected_consumption
        ):

            raise RuntimeError(
                "Consumo de cartas inconsistente."
            )

        record = RoundEventRecord(

            sequence=self.count + 1,

            round_number=self._round_number,

            event=event,

            payload=normalized,

            recipient=recipient,

            card_number=number,

            state_before=before.state,

            state_after=after.state,

            remaining_before=before.remaining_count,

            remaining_after=after.remaining_count,

        )

        self._records.append(record)

        self._snapshot = after_snapshot

        self._unknown = after_unknown

        return record

    def apply(self, game, event, payload=None):

        """Aplica un evento sobre una copia y conserva el historial."""

        self.verify_current(game)

        normalized = self._validate_event(
            event,
            payload,
        )

        if (
            event == GameEvent.CARD_CONFIRMED
            and game.expected_hidden
        ):

            raise ValueError(
                "La carta oculta debe reservarse sin identidad."
            )

        trial = deepcopy(game)

        trial.dispatch(
            event,
            normalized,
        )

        self.append(
            game,
            trial,
            event,
            normalized,
        )

        return trial
